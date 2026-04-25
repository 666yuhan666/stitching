import numpy as np


class MegapixScaler:
    def __init__(self, megapix, max_edge_length=None):
        self.megapix = megapix
        self.max_edge_length = max_edge_length
        self.is_scale_set = False
        self.scale = None

    def set_scale_by_img_size(self, img_size):
        megapix_scale = self.get_scale_by_resolution(img_size[0] * img_size[1])
        edge_scale = self.get_scale_by_edge_length(img_size)
        final_scale = min(megapix_scale, edge_scale)
        self.set_scale(final_scale)

    def get_scale_by_edge_length(self, img_size):
        if self.max_edge_length is None or self.max_edge_length <= 0:
            return 1.0
        max_edge = max(img_size[0], img_size[1])
        if max_edge <= self.max_edge_length:
            return 1.0
        return self.max_edge_length / max_edge

    def set_scale(self, scale):
        self.scale = scale
        self.is_scale_set = True

    def get_scale_by_resolution(self, resolution):
        if self.megapix > 0:
            return np.sqrt(self.megapix * 1e6 / resolution)
        return 1.0

    def get_scaled_img_size(self, img_size):
        width = int(round(img_size[0] * self.scale))
        height = int(round(img_size[1] * self.scale))
        return (width, height)


class MegapixDownscaler(MegapixScaler):
    @staticmethod
    def force_downscale(scale):
        return min(1.0, scale)

    def set_scale(self, scale):
        scale = self.force_downscale(scale)
        super().set_scale(scale)
