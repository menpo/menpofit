from __future__ import annotations

from typing import Any, TYPE_CHECKING
import dlib
import numpy as np

from menpo.shape import PointCloud, bounding_box

if TYPE_CHECKING:
    from menpo.image.base import Image
    from menpo.shape.graph import PointDirectedGraph
    from numpy.typing import NDArray


def all_parts(det: Any) -> list[tuple[int, int]]:  # det: dlib object
    # a list: np.vstack does not take a generator any more
    return [(p.y, p.x) for p in det.parts()]


def pointcloud_to_dlib_parts(pcloud: PointCloud) -> list[Any]:
    # dlib's points are integers: rounded, as int() would truncate them all towards zero (half a pixel on average)
    return [dlib.point(round(p[1]), round(p[0])) for p in pcloud.points]


def dlib_full_object_detection_to_pointcloud(
    full_object_detection: Any,  # a dlib.full_object_detection
) -> PointCloud:
    return PointCloud(np.vstack(all_parts(full_object_detection)), copy=False)


def dlib_rect_to_bounding_box(rect: Any) -> PointDirectedGraph:  # a dlib.rectangle
    return bounding_box((rect.top(), rect.left()), (rect.bottom(), rect.right()))


def pointcloud_to_dlib_rect(pg: PointDirectedGraph) -> Any:  # a dlib.rectangle
    min_p, max_p = pg.bounds()
    return dlib.rectangle(
        left=round(min_p[1]),
        top=round(min_p[0]),
        right=round(max_p[1]),
        bottom=round(max_p[0]),
    )


def bounding_box_pointcloud_to_dlib_fo_detection(
    bbox: PointDirectedGraph, pcloud: PointCloud
) -> Any:  # a dlib.full_object_detection
    return dlib.full_object_detection(
        pointcloud_to_dlib_rect(bbox.bounding_box()), pointcloud_to_dlib_parts(pcloud)
    )


def copy_dlib_options(options: Any) -> Any:  # dlib.shape_predictor_training_options
    new_options = dlib.shape_predictor_training_options()
    for p in sorted(filter(lambda x: "__" not in x, dir(options))):
        setattr(new_options, p, getattr(options, p))
    return new_options


def image_to_dlib_pixels(im: Image) -> NDArray[Any]:
    pixels = np.array(im.as_PILImage())
    # Only supports RGB and Grayscale
    if im.n_channels > 3:
        pixels = pixels[..., 0]
    return pixels
