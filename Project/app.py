#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Entrypoint cho Hugging Face Spaces (SDK: Gradio - ZeroGPU Free Tier).
- Khởi chạy Gradio Blocks với hàm @spaces.GPU để đáp ứng yêu cầu ZeroGPU startup.
- Gắn toàn bộ REST API của api_server.py (/health, /api/v1/classify-sentence,
  /api/v1/tts, /api/v1/tts-triplet, /api/v1/audio/{filename}) trực tiếp vào
  FastAPI server của Gradio trên cổng 7860 để Web Frontend trên Vercel gọi tới.
"""

import os
import time
import json

# Đảm bảo cache ghi vào /tmp trên môi trường Hugging Face Spaces
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
from api_server import app as api_app
from app_demo import predict_neural_prosody


def _predict_prosody_fn(text: str, act_key: str) -> str:
    res = predict_neural_prosody(text or "Chiều nay nhóm mình họp lúc năm giờ", act_key or "question")
    if res is None:
        return json.dumps({"status": "predictor_not_loaded"}, ensure_ascii=False)
    return json.dumps(res, ensure_ascii=False, indent=2)


if spaces is not None:
    _predict_prosody_fn = spaces.GPU(_predict_prosody_fn)


with gr.Blocks(title="VN-ConvTTS Backend API") as demo:
    gr.Markdown(
        "## VN-ConvTTS Backend API\n"
        "REST API đang hoạt động tại `/health`, `/api/v1/classify-sentence`, "
        "`/api/v1/tts`, `/api/v1/tts-triplet`."
    )
    with gr.Row():
        txt_in = gr.Textbox(value="Chiều nay nhóm mình họp lúc năm giờ?", label="Câu tiếng Việt")
        act_in = gr.Dropdown(choices=["question", "confirmation", "repetition"], value="question", label="Ngữ cảnh")
    btn = gr.Button("Dự đoán nhãn ngữ điệu (ProsodyPredictor)")
    out_json = gr.Code(language="json", label="Kết quả 15 cụm F0 & Duration")
    btn.click(fn=_predict_prosody_fn, inputs=[txt_in, act_in], outputs=[out_json])


def _attach_api_routes(gradio_fastapi_app):
    """Chèn các REST API route từ api_server.py vào đầu router của Gradio FastAPI app."""
    existing_paths = {getattr(r, "path", None) for r in gradio_fastapi_app.router.routes}
    api_routes = []
    for r in api_app.router.routes:
        path = getattr(r, "path", "")
        if (path == "/health" or path.startswith("/api/v1/")) and path not in existing_paths:
            api_routes.append(r)
    for r in reversed(api_routes):
        gradio_fastapi_app.router.routes.insert(0, r)
    print(f"[INFO] Attached {len(api_routes)} VN-ConvTTS REST API routes to Gradio server.")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        prevent_thread_lock=True,
        show_api=False,
        ssr_mode=False,
    )
    for target_app in (getattr(demo, "app", None), getattr(demo, "server_app", None)):
        if target_app is not None:
            _attach_api_routes(target_app)

    # Giữ tiến trình chính sống để phục vụ cả Gradio UI và REST API cho Vercel
    while True:
        time.sleep(3600)
