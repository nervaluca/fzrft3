import tkinter as tk
import numpy as np


class WaterfallBuffer:
    def __init__(self, canvas: tk.Canvas, width: int = 720, height: int = 160, scroll_down: bool = True):
        self.canvas = canvas
        self.width = width
        self.height = height
        self.scroll_down = scroll_down

        self.img = tk.PhotoImage(width=width, height=height)
        self.canvas_item = canvas.create_image(0, 0, anchor="nw", image=self.img)

        self.grid = np.zeros((height, width), dtype=np.uint8)

        idx = np.arange(256, dtype=np.int32)
        r = (idx * 20) // 255
        g = (idx * 217) // 255
        b = idx
        self.palette = [f"#{r[i]:02x}{g[i]:02x}{b[i]:02x}" for i in range(256)]

        self._flush_full()

    def _row_to_tk(self, row_u8: np.ndarray) -> str:
        colors = [self.palette[v] for v in row_u8.tolist()]
        return "{" + " ".join(colors) + "}"

    def _flush_full(self) -> None:
        rows = " ".join(self._row_to_tk(self.grid[y]) for y in range(self.height))
        self.img.tk.call(self.img, "put", rows, "-to", 0, 0, self.width, self.height)

    def push_spectrum_row(self, df_hz: float, snr_db: float, noise_rng: np.random.Generator) -> None:
        center = int(np.clip(self.width * 0.5 + df_hz * 3.0, 0, self.width - 1))
        x = np.arange(self.width, dtype=np.float32)
        amp = float(np.clip((snr_db + 8.0) / 10.0, 0.20, 1.0))

        tone = np.exp(-0.5 * ((x - center) / 7.0) ** 2) * amp * 0.85
        noise = noise_rng.random(self.width, dtype=np.float32) * 0.18
        row_u8 = np.clip((tone + noise) * 255.0, 0, 255).astype(np.uint8)

        if self.scroll_down:
            self.grid[1:] = self.grid[:-1]
            self.grid[0] = row_u8
            self.img.tk.call(
                self.img, "copy", self.img,
                "-from", 0, 0, self.width, self.height - 1,
                "-to", 0, 1,
            )
            self.img.tk.call(self.img, "put", self._row_to_tk(row_u8), "-to", 0, 0, self.width, 1)
        else:
            self.grid[:-1] = self.grid[1:]
            self.grid[-1] = row_u8
            self.img.tk.call(
                self.img, "copy", self.img,
                "-from", 0, 1, self.width, self.height,
                "-to", 0, 0,
            )
            y_last = self.height - 1
            self.img.tk.call(self.img, "put", self._row_to_tk(row_u8), "-to", 0, y_last, self.width, self.height)
