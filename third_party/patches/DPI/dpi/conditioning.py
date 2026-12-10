from abc import ABC, abstractmethod
import torch
import time

__CONDITIONING_METHOD__ = {}


def register_conditioning_method(name: str):
    def wrapper(cls):
        if __CONDITIONING_METHOD__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __CONDITIONING_METHOD__[name] = cls
        return cls

    return wrapper


def get_conditioning_method(name: str, operator, noiser, **kwargs):
    if __CONDITIONING_METHOD__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __CONDITIONING_METHOD__[name](operator=operator, noiser=noiser, **kwargs)


class ConditioningMethod(ABC):
    def __init__(self, operator, noiser, **kwargs):
        self.operator = operator
        self.noiser = noiser

    def project(self, data, noisy_measurement, **kwargs):
        return self.operator.project(data=data, measurement=noisy_measurement, **kwargs)

    def grad_and_value(self, x_prev, x_0_hat, measurement, **kwargs):
        if self.noiser.__name__ == "gaussian":
            difference = measurement - self.operator.forward(x_0_hat, **kwargs)
            norm = torch.linalg.norm(difference)
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]

        elif self.noiser.__name__ == "poisson":
            Ax = self.operator.forward(x_0_hat, **kwargs)
            difference = measurement - Ax
            norm = torch.linalg.norm(difference) / measurement.abs()
            norm = norm.mean()
            norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev)[0]

        else:
            raise NotImplementedError

        return norm_grad, norm

    @abstractmethod
    def conditioning(self, x_t, measurement, noisy_measurement=None, **kwargs):
        pass


@register_conditioning_method(name="rt-ps+")
class RayTracingPosteriorSamplingPlus(ConditioningMethod):
    def __init__(self, operator, noiser, **kwargs):
        super().__init__(operator, noiser)
        self.scale_method = kwargs.get("scale_method", "step")
        self.use_log = kwargs.get("use_log", False)
        self.scales = kwargs.get("scales", [0.1, 1.0])
        self.n_views = kwargs.get("n_views", None)
        self.spp = 16

    def conditioning(self, x_prev, x_t, x_0_hat, measurement, timestep, **kwargs):
        x_0_hat_noise = x_0_hat + 0.05 * torch.rand_like(x_0_hat)
        x_0_hat_noise = x_0_hat_noise.clamp(-1.0, 1.0)

        gts, estimations, view_masks = self.operator.forward_allviews(x_0_hat_noise, n_views=self.n_views)

        norms = []
        for gt, est, mask in zip(gts, estimations, view_masks):
            if self.use_log:
                gt, est = torch.log(gt + 1), torch.log(est + 1)
            diff = gt - est
            if mask is not None:
                m = mask.unsqueeze(0).unsqueeze(0).to(diff.device)  # (1, 1, H, W)
                n_valid = m.sum() * diff.shape[1]
                if n_valid < 1:
                    continue
                norms.append(torch.sqrt(((diff * m) ** 2).sum() / n_valid))
            else:
                norms.append(torch.linalg.norm(diff))

        if len(norms) == 0:
            return x_t, torch.tensor(0.0, device=x_t.device)

        norm = torch.stack(norms).mean()

        norm_grad = torch.autograd.grad(outputs=norm, inputs=x_prev, retain_graph=False)[0]
        norm_grad = torch.nan_to_num(norm_grad)
        while torch.abs(norm_grad).max().item() > 0.1:
            norm_grad = norm_grad * 0.1

        if self.scale_method == "step":
            if timestep >= 0.9:
                scale = 0.01
            elif timestep < 0.9 and timestep >= 0.5:
                scale = self.scales[0]
            elif timestep < 0.5 and timestep >= 0.0:
                scale = self.scales[1]

        elif self.scale_method == "linear":
            if timestep >= 0.9:
                scale = 0.01
            elif timestep < 0.9 and timestep >= 0.5:
                scale = 0.1 - (timestep - 0.9) * (self.scales[0] - 0.1) / (0.9 - 0.5)

            elif timestep < 0.5:
                scale = self.scales[0] + (timestep - 0.5) * (self.scales[0] - self.scales[1]) / 0.5
        else:
            raise NotImplementedError

        x_t -= norm_grad * scale

        norm_d = norm.detach()

        del norm_grad, norm, norms, gts, estimations, view_masks

        return x_t, norm_d
