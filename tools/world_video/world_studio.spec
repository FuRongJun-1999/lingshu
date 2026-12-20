# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files

root=Path(SPECPATH).parents[1]
entries=Path(SPECPATH)
data=collect_data_files("lingshu.world_video",includes=["assets/*"])
data+=collect_data_files("lingshu.world_video.hextrack",includes=["assets/*"])
data+=collect_data_files("lingshu.nn",includes=["assets/*.json"])
exclusions=["torch","diffusers","scipy","pyarrow","pytest","IPython","matplotlib","pandas","numpy.testing"]
common=dict(pathex=[str(root)],binaries=[],datas=data,
            hiddenimports=["PIL._tkinter_finder","lingshu.world.time_core"],excludes=exclusions,
            hookspath=[],runtime_hooks=[],noarchive=False)
a=Analysis([str(entries/"studio_entry.py")],**common)
b=Analysis([str(entries/"cli_entry.py")],**common)
pyA=PYZ(a.pure)
pyB=PYZ(b.pure)
studio=EXE(pyA,a.scripts,[],exclude_binaries=True,name="WorldStudio",console=False,upx=False)
cli=EXE(pyB,b.scripts,[],exclude_binaries=True,name="world-video",console=True,upx=False)
dist=COLLECT(studio,cli,a.binaries,b.binaries,a.datas,b.datas,name="Lingshu-World-Studio",upx=False)
