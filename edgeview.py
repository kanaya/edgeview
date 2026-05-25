#!/usr/bin/env python3
"""画像ファイルを読み込んでウィンドウに表示する。"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

CIRCLE_RADIUS = 60
CANNY_LOW = 50
CANNY_HIGH = 150


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="画像ファイル（JPEG, PNG など）を読み込んで表示する。"
    )
    parser.add_argument(
        "image",
        type=Path,
        help="表示する画像ファイルのパス",
    )
    return parser.parse_args()


def detect_edges(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)


def apply_edges_in_circle(
    display: np.ndarray,
    source: np.ndarray,
    center: tuple[int, int],
    radius: int,
) -> None:
    """円の内側にエッジ抽出結果を描画する。"""
    x, y = center
    h, w = display.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (x, y), radius, 255, cv2.FILLED)

    edges = detect_edges(source)
    edge_vis = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    display[mask > 0] = edge_vis[mask > 0]


def run_viewer(window_name: str, image: np.ndarray) -> None:
    original = image.copy()
    display = image.copy()

    def on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            apply_edges_in_circle(display, original, (x, y), CIRCLE_RADIUS)
            cv2.imshow(window_name, display)

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)
    cv2.imshow(window_name, display)
    print(
        "表示中。クリックした位置の円内にエッジ抽出を適用します。"
        "終了するには任意のキーを押すか、ウィンドウを閉じてください。"
    )

    while True:
        key = cv2.waitKey(20)
        if key != -1:
            break
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break


def main() -> int:
    args = parse_args()
    path = args.image

    if not path.is_file():
        print(f"エラー: ファイルが見つかりません: {path}", file=sys.stderr)
        return 1

    image = cv2.imread(str(path))
    if image is None:
        print(
            f"エラー: 画像を読み込めませんでした: {path}\n"
            "対応形式（JPEG, PNG, BMP, TIFF, WebP など）か確認してください。",
            file=sys.stderr,
        )
        return 1

    window_name = f"edgeview — {path.name}"
    run_viewer(window_name, image)
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
