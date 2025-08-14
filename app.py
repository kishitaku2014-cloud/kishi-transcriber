# app.py
import os
import sys
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import streamlit as st

# transcribe_video.py（同フォルダ）から関数を再利用
try:
    from transcribe_video import (
        download_audio,
        convert_to_wav,
        transcribe_local,
        transcribe_openai_api,
        write_outputs,
        slugify,
    )
except Exception as e:
    st.error(
        "transcribe_video.py の読み込みに失敗しました。同じフォルダに配置されているか確認してください。\n\n"
        f"詳細: {e}"
    )
    st.stop()

st.set_page_config(page_title="Video Transcriber", layout="centered")
st.title("🎧 ネット動画 文字起こし")

with st.sidebar:
    st.header("設定")
    use_api = st.toggle("OpenAI API を使う（要 OPENAI_API_KEY）", value=False,
                        help="オンにするとクラウドで文字起こし。オフはローカル（faster-whisper）。")
    model_size = st.selectbox("モデルサイズ（ローカル）", ["small", "medium", "large-v3"], index=0)
    device = st.selectbox("デバイス", ["auto", "cpu", "cuda"], index=0,
                          help="GPUが無ければ cpu を選択。auto は自動判定。")
    compute_type = st.selectbox("計算精度", ["auto", "int8_float16", "float16", "float32"], index=1,
                                help="軽さ重視なら int8_float16、精度重視なら float32")
    vad = st.toggle("無音区間検出（VAD）を有効にする", value=True)

    st.divider()
    outdir = st.text_input("出力ディレクトリ", value="transcripts")
    title_override = st.text_input("出力ファイル名（任意）", placeholder="未指定なら動画タイトル")

# 入力欄（URL）
url = st.text_input(
    "動画URL（YouTube 等）",
    placeholder="https://www.youtube.com/watch?v=XXXXXXXXXXX"
)

col_run, col_example = st.columns([1, 1])
with col_run:
    run = st.button("▶ 文字起こしを実行", type="primary")
with col_example:
    if st.button("サンプルURLを入力"):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        st.rerun()

# 依存チェック（ffmpeg）
if shutil.which("ffmpeg") is None:
    st.warning(
        "ffmpeg が見つかりません。Windows の場合は PowerShell で "
        "`winget install Gyan.FFmpeg` を実行し、シェルを再起動してください。"
    )

if run:
    # URL検証
    if not url or not url.startswith(("http://", "https://")):
        st.error("正しい動画URLを入力してください。")
        st.stop()

    # 出力ディレクトリ用意
    out_dir = Path(outdir)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        st.error(f"出力ディレクトリの作成に失敗しました: {e}")
        st.stop()

    # 一時フォルダは標準のテンポラリを使用
    base_tmp = Path(gettempdir())

    status_area = st.empty()
    log_area = st.container()

    try:
        with TemporaryDirectory(dir=base_tmp) as td:
            tpath = Path(td)

            with st.status("音声をダウンロード中...", expanded=True) as status:
                log_area.write("yt-dlp で音声取得")
                audio_path = download_audio(url, tpath)
                status.update(label="音声を変換中（ffmpeg）...", state="running")

            log_area.write("ffmpeg で WAV(16kHz mono) へ変換")
            wav_path = tpath / "audio_16k_mono.wav"
            convert_to_wav(audio_path, wav_path, target_sr=16000, mono=True)

            with st.status("文字起こしモデルを実行中...", expanded=True) as status:
                if use_api:
                    if not os.getenv("OPENAI_API_KEY"):
                        st.error("環境変数 OPENAI_API_KEY が設定されていません。`setx OPENAI_API_KEY \"sk-...\"` 後に新しいシェルで再実行してください。")
                        st.stop()
                    result = transcribe_openai_api(wav_path)
                    base_name = title_override or audio_path.stem
                else:
                    # ローカル（faster-whisper）
                    result = transcribe_local(
                        wav_path,
                        model_size=model_size,
                        device=device,
                        compute_type=compute_type,
                        vad_filter=vad,
                    )
                    base_name = title_override or audio_path.stem
                status.update(label="出力ファイルを保存中...", state="running")

            basepath = out_dir / slugify(base_name)
            write_outputs(result, basepath)

            status_area.success("✅ 完了しました！")
    except Exception as e:
        st.exception(e)
        st.stop()

    # ダウンロードボタン＆プレビュー
    txt_path = basepath.with_suffix(".txt")
    srt_path = basepath.with_suffix(".srt")
    vtt_path = basepath.with_suffix(".vtt")
    json_path = basepath.with_suffix(".json")

    st.subheader("ダウンロード")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.download_button("TXT", data=txt_path.read_text(encoding="utf-8"), file_name=txt_path.name)
    with col2:
        st.download_button("SRT", data=srt_path.read_text(encoding="utf-8"), file_name=srt_path.name)
    with col3:
        st.download_button("VTT", data=vtt_path.read_text(encoding="utf-8"), file_name=vtt_path.name)
    with col4:
        st.download_button("JSON", data=json_path.read_text(encoding="utf-8"), file_name=json_path.name)

    st.divider()
    st.subheader("プレビュー（先頭 1,000 文字）")
    try:
        st.text(txt_path.read_text(encoding="utf-8")[:1000])
    except Exception as e:
        st.warning(f"プレビューの読み込みに失敗しました: {e}")

    st.info(
        "⚙️ ヒント: 速度を上げたい場合はモデルサイズを small / medium に、"
        "CPUなら compute_type を int8_float16 に、GPUがあれば device を cuda + compute_type を float16 にしてください。"
    )
