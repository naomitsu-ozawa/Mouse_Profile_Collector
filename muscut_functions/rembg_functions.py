import multiprocessing
import os

from rembg import new_session, remove
from tqdm import tqdm

from muscut_functions.frame_store import DiskImageList


def remove_bg(image, session, file_name):
    rembg_img = remove(image, session=session)
    return rembg_img, file_name


def process_rembg(images, imgnames, session):
    rembg_images = DiskImageList(
        os.path.join(os.path.dirname(images.directory), "rembg_temp")
    )
    file_names = []
    images = tqdm(images)

    try:
        for image, file_name in zip(images, imgnames):
            rembg_img, file_name = remove_bg(image, session, file_name)

            rembg_images.append(rembg_img)
            file_names.append(file_name)
    finally:
        rembg_images.flush()

    return rembg_images, file_names
