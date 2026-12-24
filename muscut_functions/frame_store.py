import os
import shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2

MAX_WRITERS = min(8, os.cpu_count() or 1)
MAX_READERS = min(4, os.cpu_count() or 1)


def _write_image(path, image):
    if not cv2.imwrite(path, image):
        raise OSError(f"画像を書き込めませんでした: {path}")


def _read_image(path):
    image = cv2.imread(path, -1)
    if image is None:
        raise OSError(f"画像を読み込めませんでした: {path}")
    return image


class DiskImageList:
    """画像をストレージに置き、使うときに1枚ずつ読み込むリスト。

    メモリに載るのは、書き込み待ちと先読みの数枚だけ。
    """

    def __init__(self, directory, extension="png"):
        self.directory = str(directory)
        self.extension = extension
        self.paths = []
        self._pending = deque()
        self._writer = None
        if os.path.exists(self.directory):
            shutil.rmtree(self.directory)
        os.makedirs(self.directory)

    @classmethod
    def from_files(cls, paths, directory):
        images = cls.__new__(cls)
        images.directory = str(directory)
        images.extension = None
        images.paths = list(paths)
        images._pending = deque()
        images._writer = None
        return images

    def append(self, image):
        if self._writer is None:
            self._writer = ThreadPoolExecutor(MAX_WRITERS)
        if len(self._pending) >= MAX_WRITERS:
            self._pending.popleft().result()
        path = os.path.join(self.directory, f"{len(self.paths):06d}.{self.extension}")
        self._pending.append(self._writer.submit(_write_image, path, image))
        self.paths.append(path)

    def flush(self):
        """書き込みがすべて終わるまで待つ。失敗していれば例外を出す。"""
        writer, self._writer = self._writer, None
        if writer is not None:
            writer.shutdown(wait=True)
        while self._pending:
            self._pending.popleft().result()

    def remove(self):
        self.flush()
        shutil.rmtree(self.directory, ignore_errors=True)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        self.flush()
        return _read_image(self.paths[index])

    def __iter__(self):
        self.flush()
        with ThreadPoolExecutor(MAX_READERS) as reader:
            pending = deque()
            for path in self.paths:
                pending.append(reader.submit(_read_image, path))
                if len(pending) >= MAX_READERS:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
