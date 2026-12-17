import tkinter as tk
from tkinter import ttk


def main() -> None:
    root = tk.Tk()
    root.title("FZRFT3 Transceiver GUI (MFSK / FZRFT3)")
    root.geometry("640x320")
    ttk.Label(root, text="FZRFT3 Transceiver GUI — MODE: MFSK, SUBMODE: FZRFT3", padding=20).pack()
    root.mainloop()


if __name__ == "__main__":
    main()
