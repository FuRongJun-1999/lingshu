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
from .session import (
    REGION_MODES,
    analyze,
    export,
    get_frames,
    minimum_roi_side,
    review_physics,
    review_tracks,
    session_info,
    simulate,
    summary,
    video_reader,
)

MODES = {"常见物体": "objects", "框选跟踪": "target", "几何图形": "shapes",
         "原生框选": "native", "长时框选": "native-longterm", "遮挡核验": "native-verified",
         "轻量6.3": "hex63-lite", "回退6.2": "hex62-lite", "多图形": "shape-regions",
         "复核6.4": "hex64-lite", "找回6.5": "hex65-lite"}
POLICIES = {
    "hold": "保持位置",
    "velocity": "速度外推",
    "recent": "近期位移",
    "world": "世界图",
    "kinematic": "物理动力",
    "damped": "阻尼速度",
    "ego_hold": "镜头静止补偿",
    "ego_kinematic": "镜头补偿动力",
    "ensemble": "模型融合",
}
PHYSICS_LABELS = {
    "static": "静止",
    "uniform": "匀速直线",
    "accelerated": "匀加速",
    "projectile": "重力抛体",
    "damped": "阻尼减速",
    "circular": "平面圆周",
    "insufficient_samples": "样本不足",
}
INK = "#212722"
PAPER = "#f4f5ef"
ACCENT = "#176954"
MINT = "#79dfb5"
AMBER = "#ffbf64"
CORAL = "#ff8566"


def _withheld_text(record):
    reasons = {
        "texture_change": "纹理突变",
        "weak_identity": "身份依据不足",
        "anchor_drift": "与初始目标不符",
        "unverified_identity": "尚未确认原目标",
        "duplicate_texture": "纹理更符合另一目标",
        "duplicate_lock_motion_jump": "疑似重复跟踪",
    }
    items = (record or {}).get("withheld") or []
    if not items:
        return ""
    first = items[0]
    count = f" 等 {len(items)} 个目标" if len(items) > 1 else ""
    reason = reasons.get(first["reason"], "待核验")
    return f"暂不确认  {first['suppressed']}（{reason}）{count}"


def _radius_lines(obj):
    evidence = obj.get("radius_evidence") or {}
    source = ""
    if evidence.get("method") == "rolling_quantile":
        source = f" · 同类 {evidence['samples']} 次"
    elif evidence.get("method") == "track":
        source = " · 本轨迹" if obj.get("evidence") else " · 初始值"
    current = f"下步半径  {obj['radius_px']:.1f} px{source}"
    receipt = obj.get("verified") or {}
    error = receipt.get("error_px")
    if error is None:
        previous = "上步误差  暂无核验"
    elif "radius_px" not in receipt:
        previous = f"上步误差  {error:.1f} px"
    else:
        previous = f"上步误差/半径  {error:.1f}/{receipt['radius_px']:.1f} px"
    return current + "\n" + previous


def _iter_roi_boxes(roi):
    if not roi:
        return []
    if isinstance(roi, (list, tuple)) and len(roi) == 4 and all(isinstance(v, (int, float)) for v in roi):
        return [list(roi)]
    if isinstance(roi, (list, tuple)) and all(isinstance(b, (list, tuple)) and len(b) == 4 for b in roi):
        return [list(b) for b in roi]
    return []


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
        self.mode = tk.StringVar(value="轻量6.3")
        self.icons = {}
        self.status = tk.StringVar(value="就绪")
        self.title = tk.StringVar(value="未打开视频")
        self.counter = tk.StringVar(value="00:00")
        self.details = tk.StringVar(value="等待观察")
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(50, self.poll)
        self.demo_path = Path(demo) if demo else ASSETS / "demo.avi"
        if not demo and (ASSETS / "example.sqlite").is_file():
            self.real_demo()
        elif self.demo_path.is_file():
            self.load_demo()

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
        if glyph and glyph not in self.icons:
            with Image.open(ASSETS / (glyph + ".png")) as icon:
                self.icons[glyph] = ImageTk.PhotoImage(icon, master=self.root)
        return tk.Button(
            parent,
            text=text,
            command=fn,
            relief="flat",
            bd=0,
            image=self.icons.get(glyph),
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

    def _observation_pane(self):
        """Keep the tools below a long observation reachable even in a small window."""
        view = tk.Canvas(self.sidebar, highlightthickness=0, bg=PAPER)
        view.pack(fill="both", expand=True)
        bar = ttk.Scrollbar(self.sidebar, orient="vertical", command=view.yview)
        view.configure(yscrollcommand=bar.set)
        content = tk.Frame(view, bg=PAPER, padx=10, pady=8)
        window = view.create_window(0, 0, anchor="nw", window=content)

        def layout(event):
            view.itemconfigure(window, width=view.winfo_width())
            view.configure(scrollregion=view.bbox(window))
            if content.winfo_reqheight() > view.winfo_height():
                bar.pack(before=view, side="right", fill="y")
            else:
                bar.pack_forget()
                view.yview_moveto(0)

        view.bind("<Configure>", layout)
        content.bind("<Configure>", layout)
        return content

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
        self.sidebar = tk.Frame(body, width=262, bg=PAPER)
        self.sidebar.pack(side="right", fill="y")
        self.sidebar.pack_propagate(False)
        side = self._observation_pane()
        self.heading(side, "分析模式")
        segment = tk.Frame(side, bg=PAPER)
        segment.pack(fill="x", pady=(3, 5))
        self.selectors = []
        for column in range(3):
            segment.columnconfigure(column, weight=1, uniform="tracking-mode")
        titles = ("物体", "ViT框选", "几何", "原生框选", "长时框选", "遮挡核验",
                  "轻量6.3", "回退6.2", "多图形", "复核6.4", "找回6.5")
        for index, (name, title) in enumerate(zip(MODES, titles, strict=True)):
            control = tk.Radiobutton(
                segment,
                text=title,
                value=name,
                variable=self.mode,
                indicatoron=False,
                relief="flat",
                bd=0,
                pady=2,
                bg="#e3e6e0",
                selectcolor="#b7dece",
                command=self.mode_changed,
            )
            control.grid(row=index // 3, column=index % 3, sticky="ew", padx=1, pady=1)
            self.selectors.append(control)
        actions = tk.Frame(side, bg=PAPER)
        actions.pack(fill="x", pady=(0, 6))
        self.roi_button = self.button(actions, "重新框选", self.pick_roi)
        self.runbutton = self.button(actions, "开始分析", self.run_or_pause, True)
        for button in (self.roi_button, self.runbutton):
            button.configure(padx=5)
            button.pack(side="left", fill="x", expand=True, padx=1)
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
        self.objects.pack(fill="x", pady=4)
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
            side="bottom", fill="x", pady=3
        )
        self.sim_button = self.button(side, "比较关系推演", self.simulate_frame)
        self.sim_button.pack(side="bottom", fill="x", pady=3)
        reports = tk.Frame(side, bg=PAPER)
        reports.pack(side="bottom", fill="x", pady=3)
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

    def load_source(self, path, mode="hex63-lite"):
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
            title="打开会话",
            filetypes=[("世界模型会话", "*.sqlite *.db"), ("所有文件", "*")],
        )
        if not path:
            return
        try:
            info = session_info(path)
            selected = filedialog.askopenfilename(title="选取会话对应的源视频")
            if not selected:
                return
            source = Path(selected)
            from .session import file_hash

            if file_hash(source) != info["sha256"]:
                raise ValueError("视频内容与会话不一致")
            self.load_source(source, info["mode"])
            self.db = Path(path)
            self.complete = info["complete"]
            self.roi = info["roi"]
            self.seek(max(0, info["last_frame"]))
            self.status.set("已完成" if info["complete"] else "已暂停，可继续分析")
            self.reset_controls()
        except self.session_errors as e:
            self.fail(e)

    def reset_controls(self):
        for control in self.selectors:
            control.configure(state="disabled" if self.busy else "normal")
        self.roi_button.configure(
            state="normal"
            if MODES[self.mode.get()] in REGION_MODES and not self.busy
            else "disabled"
        )
        if "pause" not in self.icons:
            with Image.open(ASSETS / "pause.png") as icon:
                self.icons["pause"] = ImageTk.PhotoImage(icon, master=self.root)
        finished = self.complete
        self.stats_button.configure(state="normal" if self.db and not self.busy else "disabled")
        self.review_button.configure(state="normal" if self.db and not self.busy else "disabled")
        self.runbutton.configure(
            text="暂停并保存"
            if self.busy
            else ("分析完成" if finished else "继续分析" if self.db else "开始分析"),
            state="disabled" if finished else "normal",
            image=self.icons["pause" if self.busy else "play"],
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
        if MODES[self.mode.get()] in REGION_MODES:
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
            or MODES[self.mode.get()] not in REGION_MODES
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
        mode = MODES[self.mode.get()]
        minimum = minimum_roi_side(mode)
        if min(box[2:]) >= minimum:
            append_multi = bool(getattr(e, "state", 0) & 0x0001) and bool(self.roi)
            if append_multi and mode == "hex65-lite":
                self.status.set("找回6.5 仅支持单目标，多目标请使用复核6.4")
                self.paint()
                return
            self.close_panel()
            if append_multi:
                existing = _iter_roi_boxes(self.roi)
                existing.append(box)
                self.roi = existing
                self.status.set(f"已选定 {len(existing)} 个目标框（Shift+拖拽可继续追加）")
            else:
                self.roi = box
                hint = "仅单目标" if mode == "hex65-lite" else "Shift+拖拽可追加多目标"
                self.status.set(f"目标框已选定  ·  {box[2]} × {box[3]} px（{hint}）")
            self.db = None
            self.complete = False
            self.reset_controls()
        self.paint()

    def run_or_pause(self):
        if self.busy:
            self.stop_event.set()
            self.status.set("正在保存")
            return
        if not self.source:
            return
        mode = MODES[self.mode.get()]
        if mode in REGION_MODES and not self.roi:
            self.pick_roi()
            return
        if not self.db:
            path = filedialog.asksaveasfilename(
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
                    source, db, mode, roi, stop=self.stop_event.is_set, progress=update
                )
                self.messages.put(("done", info))
            except self.session_errors as exc:
                self.messages.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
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
        self.root.after(50, self.poll)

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
        self.canvas.delete("forecast_radius")
        withheld = _withheld_text(self.record)
        if obj:
            x, y = obj["next_xy"]
            if self.mapping:
                ox, oy, s = self.mapping
                px, py, radius = ox + x * s, oy + y * s, obj["radius_px"] * s
                self.canvas.create_oval(
                    px - radius, py - radius, px + radius, py + radius,
                    outline=AMBER, width=2, tags=("forecast_radius",),
                )
            policy_label = POLICIES.get(obj["mode"], obj["mode"])
            shape = obj.get("shape_evidence") or {}
            shape_line = ""
            if "overlap" in shape:
                shape_line = f"\n轮廓重合  {shape['overlap']:.1%}"
            elif "bars" in shape:
                shape_line = f"\n竖条  {shape['bars']} 根 · 周期 {shape['period']:.1f} 分析像素"
            if "hex_label" in shape:
                shape_line += " · 已修正"
            relocated = obj.get("relocalization")
            if relocated and relocated.get("reason") == "confirmed_identity":
                shape_line += f"\n重新捕获  身份相似度 {relocated['similarity']:.2f}"
            elif relocated:
                shape_line += f"\n纹理重定位  与首帧相似度 {relocated['similarity']:.2f}"
            depth = obj.get("depth")
            depth_line = (
                f"\n相对深度  {depth['relative_depth']:.2f} ({depth['depth_trend']})"
                if isinstance(depth, dict) and "relative_depth" in depth
                else ""
            )
            cam = (self.record or {}).get("camera")
            cam_line = (
                f"\n镜头补偿  dx={cam['dx']:+.1f}, dy={cam['dy']:+.1f} px"
                if isinstance(cam, dict) and cam.get("valid") and (abs(cam.get("dx", 0.0)) >= 0.25 or abs(cam.get("dy", 0.0)) >= 0.25)
                else ""
            )
            occ_lines = []
            for inter in (self.record or {}).get("interactions") or []:
                if inter.get("front_id") and (obj["id"] in inter.get("pair", [])):
                    occ_lines.append(f"{inter['front_id']} 在 {inter['back_id']} 前")
            occ_line = ("\n遮挡序  " + "；".join(occ_lines[:2])) if occ_lines else ""
            self.details.set(
                f"下一帧  ({x:.1f}, {y:.1f})\n预测方式  {policy_label}\n"
                + _radius_lines(obj)
                + shape_line
                + depth_line
                + cam_line
                + occ_line
                + ("\n" + withheld if withheld else "")
            )
        elif withheld:
            self.details.set(withheld)
        else:
            lost = (self.record or {}).get("unseen", [])
            latent = (self.record or {}).get("latent") or {}
            if lost:
                parts = []
                for eid in lost:
                    lat = latent.get(eid) or {}
                    occ = lat.get("occluded_by")
                    parts.append(f"{eid}（被 {occ} 遮挡）" if occ else eid)
                self.details.set("遮挡外推  " + "，".join(parts))
            else:
                report = (self.record or {}).get("shape_regions")
                if report and report.get("ambiguous_regions"):
                    self.details.set("同一区域有不同解释，暂不确认")
                elif report and (report.get("reason") or report.get("skipped_stripe_channels")):
                    self.details.set("候选区域过多，暂不确认")
                elif report and report.get("rejected_disks"):
                    disk = report["rejected_disks"][0]
                    if disk["oval"] > 0.05:
                        self.details.set("长短轴差异较大，暂不确认为圆")
                    else:
                        self.details.set(f"轮廓一圈呈现 {disk['harmonic']} 次起伏，暂不确认为圆")
                else:
                    self.details.set("本帧没有观察" if self.record else "等待分析")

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
        self.photo = ImageTk.PhotoImage(image, master=self.root)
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
        for eid, lat in ((self.record or {}).get("latent") or {}).items():
            ex, ey = lat["expected_xy"]
            rad = max(4.0, float(lat.get("radius_px", 8.0)) * s)
            lx, ly = ox + ex * s, oy + ey * s
            c.create_oval(
                lx - rad,
                ly - rad,
                lx + rad,
                ly + rad,
                outline=CORAL,
                width=2,
                dash=(4, 3),
            )
            c.create_line(lx - 4, ly, lx + 4, ly, fill=CORAL, width=1)
            c.create_line(lx, ly - 4, lx, ly + 4, fill=CORAL, width=1)
            occ = lat.get("occluded_by")
            tag = f"{eid} ← {occ}" if occ else f"{eid} 遮挡外推"
            c.create_text(lx + 4, ly - rad - 2, text=tag, fill=CORAL, anchor="sw")
        if self.roi and self.number == 0 and not objects:
            boxes = _iter_roi_boxes(self.roi)
            for idx, (x, y, bw, bh) in enumerate(boxes):
                c.create_rectangle(
                    ox + x * s,
                    oy + y * s,
                    ox + (x + bw) * s,
                    oy + (y + bh) * s,
                    outline=MINT,
                    width=2,
                )
                if len(boxes) > 1:
                    c.create_text(
                        ox + x * s + 3,
                        oy + y * s + 2,
                        text=f"T{idx + 1:05d}",
                        fill=MINT,
                        anchor="nw",
                    )
        self.inspect()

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
        patrol = tk.BooleanVar(window, False)
        intercept = tk.BooleanVar(window, False)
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
            demo = VisualApproach(side.get(), target_motion="patrol" if patrol.get() else "stationary",
                                  policy="intercept" if intercept.get() else "predictive")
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
            if row["at_goal"]:
                distance += " · 相机已确认相遇"
            status.set(f"第 {row['frame']} 帧　{action}　目标 {demo.target_track} {seen}\n{distance}")
            draw()

        for value, label in (("left", "左目标"), ("right", "右目标")):
            ttk.Radiobutton(toolbar, text=label, variable=side, value=value,
                            command=restart).pack(side="left")
        ttk.Checkbutton(toolbar, text="遮挡目标", variable=occluded).pack(side="right")
        options = ttk.Frame(window, padding=(8, 0, 8, 5))
        options.pack(fill="x")
        ttk.Checkbutton(options, text="往返移动", variable=patrol, command=restart).pack(side="left")
        ttk.Checkbutton(options, text="四步相遇", variable=intercept, command=restart).pack(side="left")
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
                try:
                    phys = review_physics(db)
                    report = dict(report, physics=phys.get("tracks", {}))
                except self.session_errors:
                    report = dict(report, physics={})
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
        details = tk.StringVar()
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
        gap_count = tk.StringVar()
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
            pinfo = (report.get("physics") or {}).get(self.review_id)
            phys_line = ""
            if isinstance(pinfo, dict) and pinfo.get("kind") and pinfo["kind"] != "insufficient_samples":
                kind_zh = PHYSICS_LABELS.get(pinfo["kind"], pinfo["kind"])
                rms = pinfo.get("residual_rms")
                rms_str = f" (rms {rms:.2f})" if isinstance(rms, (int, float)) else ""
                phys_line = f"\n物理规律 {kind_zh}{rms_str}"
            details.set(f"{track['label']}  ·  观测 {track['observations']} 帧\n"
                        f"首帧 {track['first_frame']}  ·  末次观测 {track['last_frame']}\n{error}{phys_line}")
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
            var = tk.StringVar(value=default)
            ttk.Combobox(
                dialog, textvariable=var, values=options, state="readonly", width=10
            ).grid(row=row, column=1, pady=6, sticky="ew")
            fields.append(var)
        result = tk.StringVar(value="")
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
        self.stop_playback()
        if self.review_stop is not None:
            self.review_stop.set()
        if self.play_reader is not None:
            self.play_reader.release()
            self.play_reader = None
        if self.busy:
            self.closing = True
            self.stop_event.set()
            self.status.set("正在提交最后一帧")
        else:
            self.root.destroy()


def main():
    if tk is None:
        raise RuntimeError("请使用带 Tk 的 Python 运行桌面工作台")
    root = tk.Tk()
    Studio(root)
    root.mainloop()
