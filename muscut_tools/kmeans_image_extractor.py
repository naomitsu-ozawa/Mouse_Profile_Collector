import os
from pathlib import Path

import cv2
from tqdm import tqdm

from muscut_functions.frame_store import DiskImageList
from muscut_tools import kmeans


def main(movie_path, format_flag, cluster_num, kmeans_cnn):
    if cluster_num is None:
        cluster_num = int(input("\033[32m抽出する枚数を入力してください\033[0m >"))
    else:
        pass
    # source video path
    movie_file = movie_path
    movie_file_name = Path(movie_file).stem
    # 保存先
    save_path = f"video_to_image/kmeans/{movie_file_name}"
    os.makedirs(save_path, exist_ok=True)

    for_kmeans_array = []
    for_kmeans_fullframe = DiskImageList(f"{save_path}/fullframe_temp", format_flag)
    for_kmeans_frame_no = []

    cv2movie = cv2.VideoCapture(movie_file)
    nframe = int(cv2movie.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = range(nframe)

    for idx, frame in tqdm(enumerate(frames)):
        ret, frame = cv2movie.read()
        if not ret:
            break
        for_kmeans_array.append(cv2.resize(frame, (224, 224)))
        for_kmeans_fullframe.append(frame)
        for_kmeans_frame_no.append(idx)
    cv2movie.release()
    for_kmeans_fullframe.flush()

    kmeans.kmeans_main(
        save_path,
        movie_file_name,
        for_kmeans_array,
        cluster_num,
        format_flag,
        for_kmeans_frame_no,
        kmeans_cnn,
        dev_flag=False,
        for_kmeans_fullframe=for_kmeans_fullframe,
    )
    for_kmeans_fullframe.remove()
    print("\033[32mAll Done!\033[0m")
