"""Native desktop workbench. All inference and persistence run off the Tk thread."""

import queue
import sqlite3
import threading
import time
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import Image, ImageTk
except ModuleNotFoundError as exc:
    if exc.name not in {"tkinter", "_tkinter"}:
        raise
    tk = None

from .perception import ASSETS
from .session import analyze, export, get_frames, review_tracks, session_info, simulate, summary, video_reader

MODES = {"常见物体": "objects", "框选跟踪": "target", "几何图形": "shapes"}
TRACKERS = {"ViTTrack": "vittrack", "NanoTrack V3": "nanotrack-v3"}
POLICIES = {"hold": "保持位置", "velocity": "速度外推", "recent": "近期位移", "world": "世界图"}
INK = "#212722"
PAPER = "#f4f5ef"
ACCENT = "#176954"
MINT = "#79dfb5"
AMBER = "#ffbf64"


def clock_text(t):
    s = int(t)
    return (
        f"{s // 3600:d}:{(s // 60) % 60:02d}:{s % 60:02d}"
        if s >= 3600
        else f"{s // 60:02d}:{s % 60:02d}"
    )


class Studio:
    def __init__(self, root, demo=None):
        import cv2

        self.cv = cv2
        self.session_errors = (OSError, ValueError, RuntimeError, sqlite3.Error, cv2.error, KeyError)
        self.root = root
        root.title("灵枢 · 世界模型工作台")
        root.geometry("1140x725")
        root.minsize(880, 570)
        root.configure(bg=PAPER)
        self.messages = queue.Queue()
        self.preview_queue = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.busy = False
        self.complete = False
        self.panel = None
        self.review_stop = self.review_id = None
        self.closing = False
        self.playing = False
        self.play_after = None
        self.source = self.db = self.roi = self.frame = self.record = None
        self.number = 0
        self.total = 0
        self.fps = 25.0
        self.mapping = None
        self.play_reader = None
        self.play_records = {}
        self.play_db = None
        self.anchor = None
        self._setting = False
        self.mode = tk.StringVar(root, "常见物体")
        self.tracker = tk.StringVar(root, "ViTTrack")
        self.icons = {}
        self.status = tk.StringVar(root, "就绪")
        self.title = tk.StringVar(root, "未打开视频")
        self.counter = tk.StringVar(root, "00:00")
        self.details = tk.StringVar(root, "等待观察")
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_after = root.after(50, self.poll)
        root.bind("<Destroy>", self._on_destroy, add="+")
        self.demo_path = Path(demo) if demo else ASSETS / "demo.avi"
        if not demo and (ASSETS / "example.sqlite").is_file():
            self.real_demo()
        elif self.demo_path.is_file():
            self.load_demo()

    def icon(self, name):
        if name not in self.icons:
            with Image.open(ASSETS / f"{name}.png") as image:
                self.icons[name] = ImageTk.PhotoImage(image, master=self.root)
        return self.icons[name]

    def button(self, parent, text, fn, primary=False):
        glyph = {
            "打开视频": "folder-open",
            "打开会话": "database",
            "演示": "shapes",
            "实拍示例": "film",
            "视觉行动": "scan",
            "推进一帧": "play",
            "重新框选": "scan",
            "开始分析": "play",
            "播放": "play-dark",
            "导出记录": "download",
            "比较关系推演": "git-compare-arrows",
        }.get(text)
        return tk.Button(
            parent,
            text=text,
            command=fn,
            relief="flat",
            bd=0,
            image=self.icon(glyph) if glyph else None,
            compound="left",
            font=("Microsoft YaHei UI", 10),
            padx=13,
            pady=6,
            cursor="hand2",
            bg=ACCENT if primary else "#e5e9df",
            fg="white" if primary else INK,
            activebackground="#c3dfce",
            activeforeground=INK,
        )

    def _build(self):
        top = tk.Frame(self.root, bg="#ffffff", padx=20, pady=12)
        top.pack(fill="x")
        tk.Label(
            top,
            text="灵枢",
            bg="white",
            fg=ACCENT,
            font=("Microsoft YaHei UI", 20, "bold"),
        ).pack(side="left")
        tk.Label(
            top,
            text="世界模型工作台",
            bg="white",
            fg=INK,
            font=("Microsoft YaHei UI", 13),
        ).pack(side="left", padx=13)
        self.button(top, "打开视频", self.open_video, True).pack(side="right")
        self.button(top, "打开会话", self.open_db).pack(side="right", padx=8)
        self.button(top, "实拍示例", self.real_demo).pack(side="right", padx=(6, 0))
        self.button(top, "演示", self.load_demo).pack(side="right")
        self.button(top, "视觉行动", self.visual_approach).pack(side="right", padx=6)
        bottom = tk.Frame(self.root, bg="#dce2d7", padx=13, pady=4)
        bottom.pack(side="bottom", fill="x")
        tk.Label(
            bottom, textvariable=self.status, bg="#dce2d7", fg=INK, anchor="w"
        ).pack(fill="x")
        body = tk.Frame(self.root, bg=PAPER)
        body.pack(expand=True, fill="both")
        side = tk.Frame(body, width=262, bg=PAPER, padx=14, pady=15)
        self.sidebar = side
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        self.heading(side, "分析模式")
        segment = tk.Frame(side, bg=PAPER)
        segment.pack(fill="x", pady=(3, 8))
        self.selectors = []
        for name, title in zip(MODES, ("物体", "框选", "几何")):
            control = tk.Radiobutton(
                segment,
                text=title,
                value=name,
                variable=self.mode,
                indicatoron=False,
                relief="flat",
                bd=0,
                pady=6,
                bg="#e3e6e0",
                selectcolor="#b7dece",
                command=self.mode_changed,
            )
            control.pack(side="left", fill="x", expand=True, padx=1)
            self.selectors.append(control)
        self.roi_button = self.button(side, "重新框选", self.pick_roi)
        self.roi_button.pack(fill="x", pady=(0, 8))
        self.tracker_menu = ttk.Combobox(side, values=list(TRACKERS), textvariable=self.tracker, state="readonly")
        self.runbutton = self.button(side, "开始分析", self.run_or_pause, True)
        self.runbutton.pack(fill="x", pady=(0, 18))
        self.heading(side, "当前帧观察")
        self.objects = ttk.Treeview(
            side, columns=("id", "class", "score"), show="headings", height=6
        )
        for col, name, width in (
            ("id", "编号", 60),
            ("class", "类别", 80),
            ("score", "得分", 50),
        ):
            self.objects.heading(col, text=name)
            self.objects.column(col, width=width, minwidth=42, anchor="w")
        self.objects.pack(fill="x", pady=6)
        self.objects.bind("<<TreeviewSelect>>", self.inspect)
        tk.Label(
            side,
            textvariable=self.details,
            anchor="nw",
            justify="left",
            wraplength=220,
            bg=PAPER,
            fg=INK,
            font=("Microsoft YaHei UI", 10),
        ).pack(fill="x")
        self.button(side, "导出记录", self.save_export).pack(
            side="bottom", fill="x", pady=4
        )
        self.sim_button = self.button(side, "比较关系推演", self.simulate_frame)
        self.sim_button.pack(side="bottom", fill="x", pady=4)
        reports = tk.Frame(side, bg=PAPER)
        reports.pack(side="bottom", fill="x", pady=4)
        self.stats_button = self.button(reports, "会话统计", self.statistics)
        self.stats_button.pack(side="left", expand=True, fill="x", padx=(0, 2))
        self.review_button = self.button(reports, "轨迹复盘", self.open_review)
        self.review_button.pack(side="left", expand=True, fill="x", padx=(2, 0))
        left = tk.Frame(body, bg="#202620", padx=10, pady=9)
        left.pack(side="left", fill="both", expand=True)
        tk.Label(
            left,
            textvariable=self.title,
            bg="#202620",
            fg="#e9eee6",
            anchor="w",
            font=("Microsoft YaHei UI", 11),
        ).pack(fill="x", pady=(0, 6))
        controls = tk.Frame(left, bg="#202620")
        controls.pack(side="bottom", fill="x", pady=(6, 0))
        self.playbutton = self.button(controls, "播放", self.toggle_play)
        self.playbutton.pack(side="left")
        self.slider = ttk.Scale(controls, from_=0, to=1, command=self.scrub)
        self.slider.pack(side="left", expand=True, fill="x", padx=8)
        tk.Label(
            controls, textvariable=self.counter, bg="#202620", fg="white", width=15
        ).pack(side="right")
        self.canvas = tk.Canvas(
            left, bg="#111611", highlightthickness=0, cursor="crosshair"
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.paint())
        self.canvas.bind("<ButtonPress-1>", self.begin_box)
        self.canvas.bind("<B1-Motion>", self.drag_box)
        self.canvas.bind("<ButtonRelease-1>", self.end_box)

    @staticmethod
    def heading(parent, text):
        tk.Label(
            parent,
            text=text,
            bg=PAPER,
            fg=INK,
            anchor="w",
            font=("Microsoft YaHei UI", 11, "bold"),
        ).pack(fill="x")

    def fail(self, exc):
        self.status.set(str(exc))
        messagebox.showerror("灵枢", str(exc), parent=self.root)

    def open_video(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(
            parent=self.root,
            title="打开视频",
            filetypes=[
                ("视频", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                ("所有文件", "*"),
            ],
        )
        if path:
            try:
                self.load_source(path)
            except self.session_errors as e:
                self.fail(e)

    def load_demo(self):
        if self.busy:
            return
        if not self.demo_path.is_file():
            self.fail("找不到演示视频")
            return
        self.load_source(self.demo_path, "shapes")

    def real_demo(self):
        if not self.busy:
            try:
                self.load_source(ASSETS / "real-demo.avi", "objects")
                if (ASSETS / "example.sqlite").is_file():
                    self.db = ASSETS / "example.sqlite"
                    self.complete = True
                    self.seek(60)
                    self.status.set("实拍示例  ·  已完成")
                    self.reset_controls()
            except self.session_errors as exc:
                self.fail(exc)

    def load_source(self, path, mode="objects"):
        with video_reader(path) as cap:
            ok, first = cap.read()
            if not ok:
                raise ValueError("视频首帧无法解码")
            total = max(1, int(cap.get(self.cv.CAP_PROP_FRAME_COUNT)))
            fps = cap.get(self.cv.CAP_PROP_FPS) or 25
        self.stop_playback()
        if self.play_reader is not None:
            self.play_reader.release()
            self.play_reader = None
        self.source, self.frame, self.total, self.fps = Path(path), first, total, fps
        self.play_records.clear()
        self.play_db = None
        self.db = self.roi = self.record = None
        self.complete = False
        self.close_panel()
        self.number = 0
        self.mode.set(next(k for k, v in MODES.items() if v == mode))
        self.tracker.set("ViTTrack")
        self.title.set(self.source.name)
        self.slider.configure(to=max(1, self.total - 1))
        self.status.set(
            f"{first.shape[1]} × {first.shape[0]}  ·  {fps:.2f} fps  ·  {total} 帧"
        )
        self.show(first, None, 0)
        self.reset_controls()

    def open_db(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(
            parent=self.root,
            title="打开会话",
            filetypes=[("世界模型会话", "*.sqlite *.db"), ("所有文件", "*")],
        )
        if not path:
            return
        try:
            info = session_info(path)
            selected = filedialog.askopenfilename(parent=self.root, title="选取会话对应的源视频")
            if not selected:
                return
            source = Path(selected)
            from .session import file_hash

            if file_hash(source) != info["sha256"]:
                raise ValueError("视频内容与会话不一致")
            engine = info.get("tracker", "vittrack")
            if info["mode"] == "target" and engine not in TRACKERS.values():
                raise ValueError(f"会话使用了未知的跟踪器 {engine}")
            self.load_source(source, info["mode"])
            self.db = Path(path)
            self.complete = info["complete"]
            self.roi = info["roi"]
            if info["mode"] == "target":
                self.tracker.set(next(k for k, v in TRACKERS.items() if v == engine))
            self.seek(max(0, info["last_frame"]))
            self.status.set("已完成" if info["complete"] else "已暂停，可继续分析")
            self.reset_controls()
        except self.session_errors as e:
            self.fail(e)

    def reset_controls(self):
        if self.mode.get() == "框选跟踪":
            self.tracker_menu.pack(before=self.runbutton, fill="x", pady=(0, 6))
            self.tracker_menu.configure(state="disabled" if self.db or self.busy else "readonly")
        else:
            self.tracker_menu.pack_forget()
        for control in self.selectors:
            control.configure(state="disabled" if self.busy else "normal")
        self.roi_button.configure(
            state="normal"
            if self.mode.get() == "框选跟踪" and not self.busy
            else "disabled"
        )
        finished = self.complete
        self.stats_button.configure(state="normal" if self.db and not self.busy else "disabled")
        self.review_button.configure(state="normal" if self.db and not self.busy else "disabled")
        self.runbutton.configure(
            text="暂停并保存"
            if self.busy
            else ("分析完成" if finished else "继续分析" if self.db else "开始分析"),
            state="disabled" if finished else "normal",
            image=self.icon("pause" if self.busy else "play"),
            disabledforeground="#e5efe7",
        )

    def mode_changed(self, *args):
        if self.busy:
            return
        self.stop_playback()
        self.db = self.roi = self.record = None
        self.complete = False
        self.close_panel()
        self.seek(0)
        self.reset_controls()
        if self.mode.get() == "框选跟踪":
            self.status.set("请在第一帧拖框选中目标")

    def pick_roi(self):
        if self.busy or self.source is None:
            return
        self.stop_playback()
        self.close_panel()
        self.db = self.roi = None
        self.complete = False
        self.seek(0)
        self.reset_controls()
        self.status.set("请在第一帧拖框选中目标")

    def begin_box(self, e):
        if (
            self.busy
            or self.playing
            or self.mode.get() != "框选跟踪"
            or self.number != 0
        ):
            return
        self.anchor = (e.x, e.y)

    def drag_box(self, e):
        if not self.anchor:
            return
        self.canvas.delete("drag")
        self.canvas.create_rectangle(
            *self.anchor, e.x, e.y, outline=MINT, width=2, tags="drag"
        )

    def end_box(self, e):
        if not self.anchor or not self.mapping:
            return
        a, b = self.anchor
        self.anchor = None
        ox, oy, s = self.mapping
        from .perception import clip_box

        box = clip_box(
            (
                (min(a, e.x) - ox) / s,
                (min(b, e.y) - oy) / s,
                abs(a - e.x) / s,
                abs(b - e.y) / s,
            ),
            self.frame.shape[1],
            self.frame.shape[0],
        )
        if min(box[2:]) >= 8:
            self.close_panel()
            self.roi = box
            self.db = None
            self.complete = False
            self.reset_controls()
            self.status.set(f"目标框已选定  ·  {box[2]} × {box[3]} px")
        self.paint()

    def run_or_pause(self):
        if self.busy:
            self.stop_event.set()
            self.status.set("正在保存")
            return
        if not self.source:
            return
        mode = MODES[self.mode.get()]
        tracker = TRACKERS[self.tracker.get()] if mode == "target" else None
        if mode == "target" and not self.roi:
            self.pick_roi()
            return
        if not self.db:
            path = filedialog.asksaveasfilename(
                parent=self.root,
                title="选择会话保存位置",
                defaultextension=".sqlite",
                initialfile=self.source.stem + ".sqlite",
                filetypes=[("世界模型会话", "*.sqlite")],
            )
            if not path:
                return
            self.db = Path(path)
        if self.db.is_file():
            try:
                info = session_info(self.db)
                from .session import file_hash

                if (info["mode"] != mode or info["roi"] != self.roi
                        or info["sha256"] != file_hash(self.source)):
                    raise ValueError("所选会话的视频、模式或目标框不同，请选择新的会话文件")
                if tracker and info.get("tracker", "vittrack") != tracker:
                    raise ValueError("所选会话的跟踪器不同，请打开原会话或选择新文件")
                if info["complete"]:
                    self.complete = True
                    self.reset_controls()
                    self.seek(info["last_frame"])
                    self.status.set("会话已完成，可回看或导出")
                    return
            except self.session_errors as e:
                self.db = None
                self.reset_controls()
                self.fail(e)
                return
        self.stop_playback()
        self.close_panel()
        self.busy = True
        self.stop_event.clear()
        self.reset_controls()
        self.status.set("分析中")
        source, db, roi = self.source, self.db, self.roi

        def worker():
            stamp = 0.0

            def update(rec, frame, total):
                nonlocal stamp
                now = time.monotonic()
                if now - stamp < 0.07 and rec["n"] != total - 1:
                    return
                stamp = now
                try:
                    self.preview_queue.get_nowait()
                except queue.Empty:
                    pass
                self.preview_queue.put_nowait((frame, rec))

            try:
                info = analyze(
                    source, db, mode, roi, stop=self.stop_event.is_set, progress=update, tracker=tracker
                )
                self.messages.put(("done", info))
            except self.session_errors as exc:
                self.messages.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        self.poll_after = None
        try:
            frame, rec = self.preview_queue.get_nowait()
            self.show(frame, rec, rec["n"])
        except queue.Empty:
            pass
        try:
            tag, result = self.messages.get_nowait()
            if tag == "review":
                self.finish_review(*result)
            else:
                self.busy = False
                self.complete = tag == "done" and result["complete"]
                if tag == "error" and self.db and not self.db.is_file():
                    self.db = None
                self.reset_controls()
                if self.closing:
                    self.root.destroy()
                    return
                if tag == "error":
                    self.fail(result)
                else:
                    self.status.set(
                        ("已完成" if result["complete"] else "已保存")
                        + f"  ·  {result['last_frame'] + 1} 帧  ·  {self.db.name}"
                    )
                    self.seek(max(0, result["last_frame"]))
        except queue.Empty:
            pass
        if not self.closing or self.busy:
            self.poll_after = self.root.after(50, self.poll)

    def show(self, frame, rec, n):
        if n != self.number and self.review_stop is None:
            self.close_panel()
        self.frame, self.record, self.number = frame, rec, n
        self._setting = True
        self.slider.set(n)
        self._setting = False
        self.counter.set(
            f"{clock_text(rec['time'] if rec else n / self.fps)}  /  {clock_text(self.total / self.fps)}"
        )
        old = self.objects.selection()
        for item in self.objects.get_children():
            self.objects.delete(item)
        for o in (rec or {}).get("objects", []):
            self.objects.insert(
                "",
                "end",
                iid=o["id"],
                values=(o["id"], o["label"], f"{o['score']:.2f}"),
            )
        ids = self.objects.get_children()
        if ids:
            self.objects.selection_set(old[0] if old and old[0] in ids else ids[0])
        self.inspect()
        self.sim_button.configure(
            state="normal"
            if self.db and not self.busy and len(ids) >= 2
            else "disabled"
        )
        self.paint()

    def inspect(self, *args):
        sel = self.objects.selection()
        obj = next(
            (
                o
                for o in (self.record or {}).get("objects", [])
                if sel and o["id"] == sel[0]
            ),
            None,
        )
        if obj:
            x, y = obj["next_xy"]
            err = (obj["verified"] or {}).get("error_px")
            self.details.set(
                f"下一帧  ({x:.1f}, {y:.1f})\n预测方式  {POLICIES[obj['mode']]}\n经验误差半径  {obj['radius_px']:.1f} px\n上帧误差  "
                + ("待验证" if err is None else f"{err:.1f} px")
            )
        else:
            lost = (self.record or {}).get("unseen", [])
            self.details.set(
                "未观测到  " + ", ".join(lost)
                if lost
                else ("本帧没有观察" if self.record else "等待分析")
            )

    def paint(self):
        if self.frame is None:
            return
        c = self.canvas
        cw, ch = max(1, c.winfo_width()), max(1, c.winfo_height())
        h, w = self.frame.shape[:2]
        s = min(cw / w, ch / h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        ox, oy = (cw - nw) / 2, (ch - nh) / 2
        self.mapping = ox, oy, s
        image = Image.fromarray(self.cv.cvtColor(self.frame, self.cv.COLOR_BGR2RGB)).resize(
            (nw, nh), Image.Resampling.BILINEAR
        )
        self.photo = ImageTk.PhotoImage(image, master=c)
        c.delete("all")
        c.create_image(ox, oy, anchor="nw", image=self.photo)
        objects = (self.record or {}).get("objects", [])
        for o in objects:
            x, y, bw, bh = o["box"]
            c.create_rectangle(
                ox + x * s,
                oy + y * s,
                ox + (x + bw) * s,
                oy + (y + bh) * s,
                outline=MINT,
                width=4 if o["id"] == self.review_id else 2,
            )
            c.create_text(
                ox + x * s + 3,
                oy + y * s + 2,
                text=o["id"] + " " + o["label"],
                fill=MINT,
                anchor="nw",
            )
            px, py = o["next_xy"]
            px = ox + px * s
            py = oy + py * s
            c.create_line(px - 5, py, px + 5, py, fill=AMBER, width=2)
            c.create_line(px, py - 5, px, py + 5, fill=AMBER, width=2)
        if self.roi and self.number == 0 and not objects:
            x, y, bw, bh = self.roi
            c.create_rectangle(
                ox + x * s,
                oy + y * s,
                ox + (x + bw) * s,
                oy + (y + bh) * s,
                outline=MINT,
                width=2,
            )

    def playback_record(self, n):
        try:
            stat = self.db.stat() if self.db is not None else None
        except FileNotFoundError:
            stat = None
        identity = (self.db, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) if stat else None
        if identity != self.play_db:
            self.play_records.clear()
            self.play_db = identity
        if identity is None:
            return None
        if n not in self.play_records:
            # Committed records are immutable. Do not cache missing frames in a
            # paused session since another writer may still append them.
            self.play_records = get_frames(self.db, n - n % 48, 48)
        return self.play_records.get(n)

    def seek(self, n):
        if self.source is None or self.busy:
            return
        n = max(0, min(self.total - 1, n))
        if self.play_reader is None:
            self.play_reader = self.cv.VideoCapture(str(self.source))
        cap = self.play_reader
        if round(cap.get(self.cv.CAP_PROP_POS_FRAMES)) != n:
            cap.set(self.cv.CAP_PROP_POS_FRAMES, n)
        ok, frame = cap.read()
        if ok:
            self.show(frame, self.playback_record(n), n)

    def scrub(self, value):
        if not self._setting and not self.busy and self.source:
            self.seek(round(float(value)))

    def stop_playback(self):
        self.playing = False
        if self.play_after is not None:
            self.root.after_cancel(self.play_after)
            self.play_after = None
        self.playbutton.configure(text="播放")

    def toggle_play(self):
        if self.busy or not self.source:
            return
        if self.playing:
            self.stop_playback()
            return
        self.playing = True
        self.playbutton.configure(text="暂停")
        if self.number >= self.total - 1:
            self.seek(0)
        self.play()

    def play(self):
        self.play_after = None
        if not self.playing:
            return
        if self.number >= self.total - 1:
            self.stop_playback()
            return
        self.seek(self.number + 1)
        self.play_after = self.root.after(max(10, round(1000 / self.fps)), self.play)

    def save_export(self):
        if not self.db or not self.db.is_file():
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="导出帧记录",
            defaultextension=".csv",
            initialfile=self.db.stem + ".csv",
            filetypes=[
                ("CSV 表格", "*.csv"),
                ("JSON Lines", "*.jsonl"),
                ("大脑状态事件", "*.events.jsonl"),
            ],
        )
        if path:
            try:
                export(self.db, path)
                self.status.set("已导出  " + str(path))
            except self.session_errors as e:
                self.fail(e)

    def visual_approach(self):
        from .approach import HEIGHT, WIDTH, VisualApproach

        existing = self.root.children.get("visual_approach")
        if existing is not None:
            existing.lift()
            return
        self.stop_playback()
        window = tk.Toplevel(self.root, name="visual_approach")
        window.title("视觉行动 · 标定平面模拟")
        window.transient(self.root)
        side = tk.StringVar(window, "right")
        occluded = tk.BooleanVar(window, False)
        status = tk.StringVar(window)
        demo = VisualApproach(side.get())
        toolbar = ttk.Frame(window, padding=8)
        toolbar.pack(fill="x")
        canvas = tk.Canvas(window, width=WIDTH * 2, height=HEIGHT * 2,
                           bg="#1c262d", highlightthickness=0)
        canvas.pack(padx=8)

        def draw():
            image = Image.fromarray(demo.image).resize((WIDTH * 2, HEIGHT * 2), Image.Resampling.NEAREST)
            canvas.photo = ImageTk.PhotoImage(image, master=window)
            canvas.delete("all")
            canvas.create_image(0, 0, anchor="nw", image=canvas.photo)
            for obj in demo.camera.objects:
                if obj["label"] != "body" and obj["id"] != demo.target_track:
                    continue
                x, y, w, h = obj["box"]
                canvas.create_rectangle(2 * x - 2, 2 * y - 2, 2 * (x + w) + 2, 2 * (y + h) + 2,
                                        outline="white")
                label_y = 2 * (y + h) + 12 if obj["label"] == "body" else 2 * y - 12
                canvas.create_text(2 * x + w, label_y, fill="white",
                                   text="身体" if obj["label"] == "body" else obj["id"])

        def initial_status():
            status.set(f"第 0 帧　目标 {demo.target_track} 已观测")
            draw()

        def restart():
            nonlocal demo
            demo = VisualApproach(side.get())
            occluded.set(False)
            initial_status()

        def advance():
            row = demo.step(occlude=occluded.get())
            action = {"east": "向东", "west": "向西", "north": "向北", "south": "向南",
                      "stay": "原地", None: "等待观测"}[row["action"]]
            seen = "已观测" if row["visibility"] == "observed" else "位置未知"
            before, after = row["distance_before"], row["distance_after"]
            distance = (f"距离 {before:g} → {after:g} 场景单位" if after is not None
                        else "距离变化待核验")
            status.set(f"第 {row['frame']} 帧　{action}　目标 {demo.target_track} {seen}\n{distance}")
            draw()

        for value, label in (("left", "左目标"), ("right", "右目标")):
            ttk.Radiobutton(toolbar, text=label, variable=side, value=value,
                            command=restart).pack(side="left")
        ttk.Checkbutton(toolbar, text="遮挡目标", variable=occluded).pack(side="right")
        tk.Label(window, textvariable=status, height=2, anchor="w", justify="left").pack(fill="x", padx=8)
        controls = ttk.Frame(window, padding=8)
        controls.pack(fill="x")
        self.button(controls, "重置", restart).pack(side="left")
        self.button(controls, "推进一帧", advance, True).pack(side="right")
        initial_status()

    def close_panel(self):
        if self.review_stop is not None:
            self.review_stop.set()
            self.review_stop = self.review_id = None
            self.paint()
        if self.panel is not None:
            self.panel.destroy()
            self.panel = None

    def open_panel(self, title):
        self.stop_playback()
        self.close_panel()
        panel = tk.Frame(self.sidebar, bg=PAPER)
        self.panel = panel
        panel.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.heading(panel, title)
        self.button(panel, "返回观察", self.close_panel).pack(side="bottom", fill="x", pady=4)
        return panel

    def statistics(self):
        if self.busy or not self.db:
            return
        try:
            stats = summary(self.db)
        except self.session_errors as exc:
            self.fail(exc)
            return
        panel = self.open_panel("会话统计")
        def pixels(metric):
            return "暂无验证" if metric is None else f"{metric:.2f} px"

        coverage = stats["empirical_coverage"]
        values = (
            ("记录帧数", stats["frames"]),
            ("轨迹数", stats["tracks"]),
            ("目标观测次数", stats["observations"]),
            ("暂失目标次数", stats["unseen_track_frames"]),
            ("可验证预测数", stats["verified"]),
            ("平均预测误差", pixels(stats["mean_error_px"])),
            ("保持位置误差", pixels(stats["mean_hold_error_px"])),
            ("落入误差半径", "暂无验证" if coverage is None else f"{coverage:.1%}"),
        )
        for label, value in values:
            row = tk.Frame(panel, bg=PAPER, pady=7)
            row.pack(fill="x")
            tk.Label(row, text=label, bg=PAPER, fg=INK).pack(side="left")
            tk.Label(row, text=value, bg=PAPER, fg=ACCENT,
                     font=("Microsoft YaHei UI", 11, "bold")).pack(side="right")

    def open_review(self):
        if self.busy or not self.db:
            return
        panel = self.open_panel("轨迹复盘")
        loading = tk.Label(panel, text="正在读取已提交记录", bg=PAPER, fg=INK)
        loading.pack(anchor="w")
        selected = self.objects.selection()
        db, cancel = self.db, threading.Event()
        self.review_stop = cancel

        def read():
            try:
                report = review_tracks(db, stop=cancel.is_set)
            except self.session_errors as exc:
                report = str(exc)
            if not cancel.is_set():
                self.messages.put(("review", (cancel, loading, selected, report)))

        threading.Thread(target=read, daemon=True).start()

    def finish_review(self, cancel, loading, selected, report):
        if cancel is not self.review_stop:
            return
        if isinstance(report, str) or not report["tracks"]:
            loading.configure(text=report if isinstance(report, str) else "已提交帧中没有目标观测")
            return
        loading.destroy()
        panel, tracks = self.panel, report["tracks"]
        picker = ttk.Combobox(panel, values=list(tracks), state="readonly")
        picker.pack(fill="x", pady=4)
        picker.set(selected[0] if selected and selected[0] in tracks else next(iter(tracks)))
        details = tk.StringVar(panel)
        tk.Label(panel, textvariable=details, bg=PAPER, fg=INK, justify="left").pack(anchor="w")

        def go_to(frame):
            self.stop_playback()
            self.seek(frame)

        sightings = tk.Frame(panel, bg=PAPER)
        sightings.pack(fill="x", pady=(4, 0))
        for label, field in (("首次观测", "first_frame"), ("末次观测", "last_frame")):
            self.button(sightings, label, lambda key=field: go_to(tracks[picker.get()][key])).pack(
                side="left", expand=True, fill="x"
            )
        peak = self.button(panel, "查看最大误差帧", lambda: go_to(tracks[picker.get()]["peak_error"]["frame"]))
        peak.pack(fill="x", pady=4)
        gap_count = tk.StringVar(panel)
        tk.Label(panel, textvariable=gap_count, bg=PAPER, fg=INK,
                 font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w")
        listing = tk.Frame(panel, bg=PAPER)
        listing.pack(fill="x", pady=4)
        intervals = tk.Variable(master=panel)
        gaps = tk.Listbox(listing, height=6, listvariable=intervals, exportselection=False)
        scroll = ttk.Scrollbar(listing, orient="vertical", command=gaps.yview)
        gaps.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        gaps.pack(fill="x")

        def selected_gap():
            selection = gaps.curselection()
            return tracks[picker.get()]["gaps"][selection[0]] if selection else None

        def jump(field):
            gap = selected_gap()
            if gap and gap[field] is not None:
                go_to(gap[field])

        actions = tk.Frame(panel, bg=PAPER)
        actions.pack(fill="x")
        start = self.button(actions, "到起点", lambda: jump("start"))
        start.pack(side="left", expand=True, fill="x")
        back = self.button(actions, "到重现帧", lambda: jump("reappeared"))
        back.pack(side="left", expand=True, fill="x")

        def update_actions(event=None):
            gap = selected_gap()
            start.configure(state="normal" if gap else "disabled")
            back.configure(state="normal" if gap and gap["reappeared"] is not None else "disabled")

        def choose(event=None):
            self.review_id = picker.get()
            track = tracks[self.review_id]
            worst = track["peak_error"]
            error = f"最大误差 {worst['error_px']:.1f} px · 第 {worst['frame']} 帧" if worst else "暂无已验证误差"
            details.set(f"{track['label']}  ·  观测 {track['observations']} 帧\n"
                        f"首帧 {track['first_frame']}  ·  末次观测 {track['last_frame']}\n{error}")
            peak.configure(state="normal" if worst else "disabled")
            gap_count.set(f"未观测区间（{len(track['gaps'])}）")
            gaps.selection_clear(0, "end")
            intervals.set([f"{g['start']} – {g['end']} 帧" for g in track["gaps"]])
            if track["gaps"]:
                gaps.selection_set(0)
                gaps.see(0)
            update_actions()
            self.paint()

        picker.bind("<<ComboboxSelected>>", choose)
        gaps.bind("<<ListboxSelect>>", update_actions)
        choose()

    def simulate_frame(self):
        if self.busy or not self.db or not self.record:
            return
        ids = [o["id"] for o in self.record["objects"]]
        if len(ids) < 2:
            return
        panel = self.open_panel("关系推演")
        tk.Label(panel, text=f"起点  ·  第 {self.number} 帧", bg=PAPER, fg=ACCENT).pack(anchor="w", pady=(4, 12))
        dialog = tk.Frame(panel, bg=PAPER)
        dialog.pack(fill="x")
        dialog.columnconfigure(1, weight=1)
        fields = []
        for row, (label, options, default) in enumerate(
            (
                ("主体", ids, ids[0]),
                ("参照", ids, ids[1]),
                ("假设", ["接近", "远离"], "接近"),
                ("预测帧数", ["1", "3", "5", "10", "30"], "5"),
            )
        ):
            tk.Label(dialog, text=label, bg=PAPER, fg=INK).grid(
                row=row, column=0, padx=(0, 8), pady=6, sticky="w"
            )
            var = tk.StringVar(dialog, default)
            ttk.Combobox(
                dialog, textvariable=var, values=options, state="readonly", width=10
            ).grid(row=row, column=1, pady=6, sticky="ew")
            fields.append(var)
        result = tk.StringVar(dialog)
        tk.Label(dialog, textvariable=result, bg=PAPER, fg=INK, justify="left",
                 anchor="w", font=("Microsoft YaHei UI", 10)).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=8
        )

        def calculate():
            try:
                ids1, ids2, action, steps = (f.get() for f in fields)
                out = simulate(
                    self.db,
                    self.number,
                    ids1,
                    ids2,
                    "seek" if action == "接近" else "flee",
                    int(steps),
                )
                check = out["baseline_check"]
                if check["status"] == "observed":
                    x, y = check["observed_xy"]
                    comparison = f"观测  ({x:.1f}, {y:.1f}) px\n原模型误差  {check['error_px']:.2f} px"
                elif check["status"] == "unobserved":
                    comparison = f"第 {check['missing_frame']} 帧缺少主体观测"
                else:
                    comparison = "目标帧尚未提交" if check["status"] == "pending" else "目标帧超出视频末尾"
                result.set(
                    f"第 {out['target_frame']} 帧\n\n"
                    f"原模型  ({out['baseline_xy'][0]:.1f}, {out['baseline_xy'][1]:.1f}) px\n"
                    f"加入假设  ({out['alternative_xy'][0]:.1f}, {out['alternative_xy'][1]:.1f}) px\n"
                    f"假设未经验证\n\n{comparison}"
                )
            except self.session_errors as exc:
                result.set(str(exc))

        self.button(dialog, "计算", calculate, True).grid(
            row=4, column=0, columnspan=2, sticky="ew", pady=8
        )

    def close(self):
        self.closing = True
        if self.busy:
            self.stop_event.set()
            self.status.set("正在提交最后一帧")
        else:
            self.root.destroy()

    def _on_destroy(self, event):
        if event.widget is not self.root:
            return
        self.closing = True
        self.stop_event.set()
        if self.review_stop is not None:
            self.review_stop.set()
        for timer in (self.poll_after, self.play_after):
            if timer is not None:
                self.root.after_cancel(timer)
        self.poll_after = self.play_after = None
        self.playing = False
        if self.play_reader is not None:
            self.play_reader.release()
            self.play_reader = None


def main():
    if tk is None:
        raise RuntimeError("请使用带 Tk 的 Python 运行桌面工作台")
    root = tk.Tk()
    Studio(root)
    root.mainloop()
