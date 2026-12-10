"""This module handles task-dependent operations (A) and noises (n) to simulate a measurement y=Ax+n."""

from torch.cuda.amp import autocast

import drjit as dr
import mitsuba as mi

mi.set_variant("cuda_ad_rgb", "llvm_ad_rgb")

from abc import ABC, abstractmethod
from torchvision import torch
import random
import numpy as np
import cv2

from util.img_utils import imread


# =================
# Operation classes
# =================

__OPERATOR__ = {}


def register_operator(name: str):
    def wrapper(cls):
        if __OPERATOR__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __OPERATOR__[name] = cls
        return cls

    return wrapper


def get_operator(name: str, **kwargs):
    if "raytracing" in name:
        name = "raytracing"
    if __OPERATOR__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __OPERATOR__[name](**kwargs)


class NonLinearOperator(ABC):
    @abstractmethod
    def forward(self, data, **kwargs):
        pass

    def project(self, data, measurement, **kwargs):
        return data + measurement - self.forward(data)


@register_operator(name="raytracing")
class RaytracingOperator(NonLinearOperator):
    def __init__(self, scene_name, image_path, n_images, ldr, scene_path, camera_path, illumi_gamma, illumi_scale, illumi_normalize, device):
        self.device = device
        self.ldr = ldr

        self.scene_name = scene_name
        self.image_path = image_path
        self.scene = mi.load_file(scene_path)
        self.cam_scene = mi.load_file(camera_path)
        self.params = mi.traverse(self.scene)
        self.cam_params = mi.traverse(self.cam_scene)

        self.n_images = n_images
        self.rgb_images = []
        self.masks = []
        for i in range(self.n_images):
            img_path = "{}/{}.png".format(self.image_path, i)
            if self.ldr:
                rgb_img = imread(img_path, gamma=1)[:, :, :3]
            else:
                rgb_img = imread("{}/{}.exr".format(self.image_path, i))[:, :, :3]
            self.rgb_images.append(rgb_img.cpu())

            raw = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            if raw is not None and raw.ndim == 3 and raw.shape[2] == 4:
                alpha = raw[:, :, 3]
                mask = torch.tensor((alpha > 127).astype(np.float32))
                self.masks.append(mask.cpu())
            else:
                self.masks.append(None)

        self.loss_fn = torch.nn.MSELoss()

        self.gamma = illumi_gamma
        self.scale = illumi_scale
        self.normal = illumi_normalize

    ############# rendering method ###################
    @dr.wrap_ad(source="torch", target="drjit")
    def render_envmap(self, envmap, spp=256):

        self.params["PerspectiveCamera.to_world"] = self.cam_params["PerspectiveCamera.to_world"]

        self.params["EnvironmentMapEmitter.data"] = envmap
        self.params.update()
        dr.eval()

        rendered_img = mi.render(self.scene, self.params, spp=spp)

        return rendered_img

    @dr.wrap_ad(source="torch", target="drjit")
    def render_view(self, envmap, cam_idx, spp=256):
        if cam_idx == 0:
            self.params["PerspectiveCamera.to_world"] = self.cam_params["PerspectiveCamera.to_world"]
        else:
            self.params["PerspectiveCamera.to_world"] = self.cam_params["PerspectiveCamera_{}.to_world".format(cam_idx)]

        self.params["EnvironmentMapEmitter.data"] = envmap
        self.params.update()
        dr.eval()

        rendered_gt = self.rgb_images[cam_idx].to(self.device)
        rendered_img = mi.render(self.scene, self.params, spp=spp)

        return rendered_gt, rendered_img

    @dr.wrap_ad(source="torch", target="drjit")
    def render_multiview(self, envmap, spp=256):

        cam = random.randint(0, self.n_images - 1)
        if cam == 0:
            self.params["PerspectiveCamera.to_world"] = self.cam_params["PerspectiveCamera.to_world"]
        else:
            self.params["PerspectiveCamera.to_world"] = self.cam_params["PerspectiveCamera_{}.to_world".format(cam)]

        self.params["EnvironmentMapEmitter.data"] = envmap
        self.params.update()
        dr.eval()

        rendered_gt = self.rgb_images[cam].to(self.device)
        rendered_img = mi.render(self.scene, self.params, spp=spp)

        return rendered_gt, rendered_img

    @dr.wrap_ad(source="torch", target="drjit")
    def render_multiview_with_material(self, envmap, basecolor, roughness, metallic, spp=256):

        cam = random.randint(0, self.n_images - 1)

        if cam == 0:
            self.params["PerspectiveCamera.to_world"] = self.cam_params["PerspectiveCamera.to_world"]
        else:
            self.params["PerspectiveCamera.to_world"] = self.cam_params["PerspectiveCamera_{}.to_world".format(cam)]

        self.params["EnvironmentMapEmitter.data"] = envmap
        self.params["OBJMesh.bsdf.base_color.data"] = basecolor
        self.params["OBJMesh.bsdf.roughness.data"] = roughness
        self.params["OBJMesh.bsdf.metallic.data"] = metallic
        self.params.update()
        dr.eval()

        rendered_gt = self.rgb_images[cam].to(self.device)
        rendered_img = mi.render(self.scene, self.params, spp=spp)

        return rendered_gt, rendered_img

    ############# forward method ###################
    def forward(self, data, spp=16, **kwargs):
        data = (data + 1.0) / 2
        data = data.clamp(0, 1)
        data = self.scale * torch.pow(data / self.normal, self.gamma)

        # envmap = torch.ones([256, 257, 3], device=self.device)
        # envmap[:, :, :3] *= 1e-8

        # envmap[:, :256, :3] = data.squeeze().permute(1, 2, 0)
        # envmap[:, 256, :3] = envmap[:, 255, :3]
        envmap = data.squeeze().permute(1, 2, 0)

        rendered_img = self.render_envmap(envmap, spp=spp)
        rendered_img = rendered_img.permute(2, 0, 1).unsqueeze(0)

        return rendered_img

    def forward_gt(self, spp=16, **kwargs):
        cam = random.randint(0, self.n_images - 1)
        rendered_img = self.rgb_images[cam].to(self.device)

        return rendered_img.permute(2, 0, 1).unsqueeze(0)

    def forward_multiview(self, data, spp=16, **kwargs):
        data_scale = (data + 1.0) / 2
        data_scale = data_scale.clamp(0, 1)
        data_scale = self.scale * torch.pow(data_scale / self.normal, self.gamma)

        # envmap = torch.ones([256, 257, 3], device=self.device)
        # envmap[:, :, :3] *= 1e-8

        # envmap[:, :256, :3] = data_scale.squeeze().permute(1, 2, 0)
        # envmap[:, 256, :3] = envmap[:, 255, :3]
        envmap = data_scale.squeeze().permute(1, 2, 0)

        rendered_gt, rendered_img = self.render_multiview(envmap, spp=spp)

        rendered_gt = rendered_gt.permute(2, 0, 1).unsqueeze(0)
        rendered_img = rendered_img.permute(2, 0, 1).unsqueeze(0)

        return rendered_gt, rendered_img

    def forward_allviews(self, data, spp=16, n_views=None, **kwargs):
        data_scale = (data + 1.0) / 2
        data_scale = data_scale.clamp(0, 1)
        data_scale = self.scale * torch.pow(data_scale / self.normal, self.gamma)

        envmap = data_scale.squeeze().permute(1, 2, 0)

        if n_views is None or n_views >= self.n_images:
            cam_indices = list(range(self.n_images))
        else:
            cam_indices = random.sample(range(self.n_images), n_views)

        gts = []
        estimations = []
        view_masks = []
        for cam_idx in cam_indices:
            rendered_gt, rendered_img = self.render_view(envmap, cam_idx, spp=spp)
            gts.append(rendered_gt.permute(2, 0, 1).unsqueeze(0))
            estimations.append(rendered_img.permute(2, 0, 1).unsqueeze(0))
            if self.masks:
                view_masks.append(self.masks[cam_idx])
            else:
                view_masks.append(None)

        return gts, estimations, view_masks


# =============
# Noise classes
# =============
__NOISE__ = {}


def register_noise(name: str):
    def wrapper(cls):
        if __NOISE__.get(name, None):
            raise NameError(f"Name {name} is already defined!")
        __NOISE__[name] = cls
        return cls

    return wrapper


def get_noise(name: str, **kwargs):
    if __NOISE__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    noiser = __NOISE__[name](**kwargs)
    noiser.__name__ = name
    return noiser


class Noise(ABC):
    def __call__(self, data):
        return self.forward(data)

    @abstractmethod
    def forward(self, data):
        pass


@register_noise(name="gaussian")
class GaussianNoise(Noise):
    def __init__(self, sigma):
        self.sigma = sigma

    def forward(self, data):
        return data + torch.randn_like(data, device=data.device) * self.sigma
