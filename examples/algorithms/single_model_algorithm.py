import torch
import torch.distributed as dist

# Enable faster cuDNN algorithms for fixed input sizes
torch.backends.cudnn.benchmark = True

# Added for mixed-precision training
from torch.amp import GradScaler, autocast

from algorithms.group_algorithm import GroupAlgorithm
from scheduler import initialize_scheduler
from optimizer import initialize_optimizer
from torch.nn import DataParallel
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from utils import move_to


class SingleModelAlgorithm(GroupAlgorithm):
    """
    An abstract class for algorithm that has one underlying model.
    """

    def __init__(self, config, model, grouper, loss, metric, n_train_steps):
        # get metrics
        self.loss = loss
        logged_metrics = [
            self.loss,
        ]
        if metric is not None:
            self.metric = metric
            logged_metrics.append(self.metric)
        else:
            self.metric = None

        # initialize models, optimizers, and schedulers
        if not hasattr(self, "optimizer") or self.optimizer is None:
            self.optimizer = initialize_optimizer(config, model)
        self.max_grad_norm = config.max_grad_norm
        scheduler = initialize_scheduler(config, self.optimizer, n_train_steps)

        # Move model to device before wrapping
        model.to(config.device)

        # Prefer DistributedDataParallel over DataParallel when available
        self.use_ddp = config.use_data_parallel
        if self.use_ddp:
            if (
                dist.is_available()
                and dist.is_initialized()
                and torch.cuda.is_available()
                and "cuda" in str(config.device)
            ):
                current_device = torch.cuda.current_device()
                model = DDP(
                    model,
                    device_ids=[current_device],
                    output_device=current_device,
                    find_unused_parameters=getattr(
                        config, "ddp_find_unused_parameters", False
                    ),
                )
            else:
                # Fallback to DataParallel if DDP not initialized
                model = DataParallel(model)

        self.batch_idx = 0
        self.gradient_accumulation_steps = config.gradient_accumulation_steps

        # Mixed-precision setup
        self.use_amp = config.use_amp
        self.scaler = GradScaler(device=config.device, enabled=self.use_amp)
        print(f"Grad scaler scale: {self.scaler.get_scale()}")
        print(f"AMP enabled: {self.use_amp}")
        print(f"GradScaler enabled: {self.scaler.is_enabled()}")

        # initialize the module
        super().__init__(
            device=config.device,
            grouper=grouper,
            logged_metrics=logged_metrics,
            logged_fields=["objective"],
            schedulers=[
                scheduler,
            ],
            scheduler_metric_names=[
                config.scheduler_metric_name,
            ],
            no_group_logging=config.no_group_logging,
        )
        self.model = model

    def get_model_output(self, x, y_true):
        with autocast(device_type=x.device.type, enabled=self.use_amp):
            if self.use_ddp:
                needs_y = self.model.module.needs_y
            else:
                needs_y = self.model.needs_y
            if needs_y:
                if self.training:
                    outputs = self.model(x, y_true)
                else:
                    outputs = self.model(x, None)
            else:
                outputs = self.model(x)
        return outputs

    def process_batch(self, batch, unlabeled_batch=None):
        """
        A helper function for update() and evaluate() that processes the batch
        Args:
            - batch (tuple of Tensors): a batch of data yielded by data loaders
            - unlabeled_batch (tuple of Tensors or None): a batch of data yielded by unlabeled data loader
        Output:
            - results (dictionary): information about the batch
                - y_true (Tensor): ground truth labels for batch
                - g (Tensor): groups for batch
                - metadata (Tensor): metadata for batch
                - y_pred (Tensor): model output for batch
                - unlabeled_g (Tensor): groups for unlabeled batch
                - unlabeled_metadata (Tensor): metadata for unlabeled batch
                - unlabeled_features (Tensor): features for unlabeled batch
        """
        x, y_true, metadata = batch
        x = move_to(x, self.device)
        y_true = move_to(y_true, self.device)
        g = move_to(self.grouper.metadata_to_group(metadata), self.device)

        outputs = self.get_model_output(x, y_true)

        results = {
            "g": g,
            "y_true": y_true,
            "y_pred": outputs,
            "metadata": metadata,
        }
        if unlabeled_batch is not None:
            x, metadata = unlabeled_batch
            x = move_to(x, self.device)
            results["unlabeled_metadata"] = metadata
            # Added for mixed-precision: wrap forward pass in autocast
            with autocast(enabled=self.use_amp):
                results["unlabeled_features"] = self.featurizer(x)
            results["unlabeled_g"] = move_to(
                self.grouper.metadata_to_group(metadata), self.device
            )
        return results

    def objective(self, results):
        raise NotImplementedError

    def evaluate(self, batch):
        """
        Process the batch and update the log, without updating the model
        Args:
            - batch (tuple of Tensors): a batch of data yielded by data loaders
        Output:
            - results (dictionary): information about the batch, such as:
                - g (Tensor)
                - y_true (Tensor)
                - metadata (Tensor)
                - outputs (Tensor)
                - y_pred (Tensor)
                - objective (float)
        """
        assert not self.is_training
        results = self.process_batch(batch)
        results["objective"] = self.objective(results).item()
        self.update_log(results)
        return self.sanitize_dict(results)

    def update(self, batch, unlabeled_batch=None, is_epoch_end=False):
        """
        Process the batch, update the log, and update the model
        Args:
            - batch (tuple of Tensors): a batch of data yielded by data loaders
            - unlabeled_batch (tuple of Tensors or None): a batch of data yielded by unlabeled data loader
            - is_epoch_end: whether this batch is the last batch of the epoch. if so, force optimizer to step,
                regardless of whether this batch idx divides self.gradient_accumulation_steps evenly
        Output:
            - results (dictionary): information about the batch, such as:
                - g (Tensor)
                - y_true (Tensor)
                - metadata (Tensor)
                - outputs (Tensor)
                - y_pred (Tensor)
                - objective (float)
        """
        assert self.is_training

        # process this batch
        results = self.process_batch(batch, unlabeled_batch)

        # update running statistics and update model if we've reached end of effective batch
        self._update(
            results,
            should_step=(
                ((self.batch_idx + 1) % self.gradient_accumulation_steps == 0)
                or (is_epoch_end)
            ),
        )
        self.update_log(results)

        # iterate batch index
        if is_epoch_end:
            self.batch_idx = 0
        else:
            self.batch_idx += 1

        # return only this batch's results
        return self.sanitize_dict(results)

    def _update(self, results, should_step=False):
        """
        Computes the objective and updates the model.
        Also updates the results dictionary yielded by process_batch().
        Should be overridden to change algorithm update beyond modifying the objective.
        """
        objective = self.objective(results)
        results["objective"] = objective.item()

        self.scaler.scale(objective).backward()

        # update model and logs based on effective batch
        if should_step:
            if self.use_amp:
                # Unscale the gradients before clipping
                self.scaler.unscale_(self.optimizer)
            if self.max_grad_norm:
                clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

            if self.use_amp:
                # Scaler steps the optimizer
                self.scaler.step(self.optimizer)
                # Update the scale for next iteration
                self.scaler.update()
            else:
                self.optimizer.step()

            self.step_schedulers(
                is_epoch=False, metrics=self.log_dict, log_access=False
            )

            # Use optimizer.zero_grad() instead of model.zero_grad()
            self.optimizer.zero_grad(set_to_none=True)
        # --- End of modified block ---

    def save_metric_for_logging(self, results, metric, value):
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                results[metric] = value.item()
            else:
                raise ValueError(
                    f"Metric value can only be a number or single-element tensor. value={value}"
                )
        else:
            results[metric] = value
