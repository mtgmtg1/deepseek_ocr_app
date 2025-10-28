import os
import re
import tempfile
import shutil
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
from transformers import AutoModel, AutoTokenizer
from PIL import Image
import uvicorn
from decouple import config as env_config
from pdf2image import convert_from_path
import PyPDF2

# Optimization imports - BetterTransformer is now in transformers
BETTERTRANSFORMER_AVAILABLE = False
try:
    # Try new transformers API (4.36+)
    from transformers.integrations import is_bettertransformer_available
    if is_bettertransformer_available():
        BETTERTRANSFORMER_AVAILABLE = True
        print("✅ BetterTransformer available (via transformers)")
    else:
        print("⚠️ BetterTransformer not available in this transformers version")
except ImportError:
    # Fallback to old optimum API
    try:
        from optimum.bettertransformer import BetterTransformer
        BETTERTRANSFORMER_AVAILABLE = True
        print("✅ BetterTransformer available (via optimum)")
    except ImportError:
        print("⚠️ BetterTransformer not available")

# -----------------------------
# Lifespan context for model loading
# -----------------------------
model = None
tokenizer = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown"""
    global model, tokenizer
    
    # Environment setup
    os.environ.pop("TRANSFORMERS_CACHE", None)
    MODEL_NAME = env_config("MODEL_NAME", default="deepseek-ai/DeepSeek-OCR")
    HF_HOME = env_config("HF_HOME", default="/models")
    os.makedirs(HF_HOME, exist_ok=True)
    
    # Load model
    print(f"🚀 Loading {MODEL_NAME}...")
    
    # Use BFloat16 for stability with gradient checkpointing for memory efficiency
    torch_dtype = torch.bfloat16
    print("📊 Using BFloat16 precision with memory optimization")
    
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )
    
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_safetensors=True,
        attn_implementation="eager",
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    ).eval().to("cuda")
    
    # Enable gradient checkpointing for memory efficiency
    if hasattr(model, 'gradient_checkpointing_enable'):
        try:
            model.gradient_checkpointing_enable()
            print("✅ Gradient checkpointing enabled for memory efficiency")
        except Exception as e:
            print(f"⚠️ Could not enable gradient checkpointing: {e}")
    
    # Pad token setup
    try:
        if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        if getattr(model.config, "pad_token_id", None) is None and getattr(tokenizer, "pad_token_id", None) is not None:
            model.config.pad_token_id = tokenizer.pad_token_id
    except Exception:
        pass
    
    # Optimization 2: Apply BetterTransformer if available
    if BETTERTRANSFORMER_AVAILABLE:
        try:
            print("🔧 Applying BetterTransformer optimization...")
            model = model.to_bettertransformer()
            print("✅ BetterTransformer applied successfully")
        except Exception as e:
            print(f"⚠️ BetterTransformer failed: {e}, continuing without it")
    
    # Optimization 3: Apply torch.compile for faster inference
    # Note: Disabled by default due to dtype compatibility issues
    # Uncomment to enable if your setup supports it
    # try:
    #     print("🔧 Applying torch.compile optimization...")
    #     model = torch.compile(model, mode="reduce-overhead")
    #     print("✅ torch.compile applied successfully")
    #     print("⏱️ First inference will be slower due to compilation...")
    # except Exception as e:
    #     print(f"⚠️ torch.compile failed: {e}, continuing without it")
    
    print("✅ Model loaded and ready!")
    
    yield
    
    # Cleanup
    print("🛑 Shutting down...")

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(
    title="DeepSeek-OCR API",
    description="Blazing fast OCR with DeepSeek-OCR model 🔥",
    version="2.0.0",
    lifespan=lifespan
)

# CORS middleware for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Prompt builder
# -----------------------------
def build_prompt(
    mode: str,
    user_prompt: str,
    grounding: bool,
    find_term: Optional[str],
    schema: Optional[str],
    include_caption: bool,
) -> str:
    """Build the prompt based on mode"""
    parts: List[str] = ["<image>"]
    mode_requires_grounding = mode in {"find_ref", "layout_map", "pii_redact"}
    if grounding or mode_requires_grounding:
        parts.append("<|grounding|>")

    instruction = ""
    if mode == "plain_ocr":
        instruction = "Free OCR."
    elif mode == "markdown":
        instruction = "Convert the document to markdown."
    elif mode == "tables_csv":
        instruction = (
            "Extract every table and output CSV only. "
            "Use commas, minimal quoting. If multiple tables, separate with a line containing '---'."
        )
    elif mode == "tables_md":
        instruction = "Extract every table as GitHub-flavored Markdown tables. Output only the tables."
    elif mode == "kv_json":
        schema_text = schema.strip() if schema else "{}"
        instruction = (
            "Extract key fields and return strict JSON only. "
            f"Use this schema (fill the values): {schema_text}"
        )
    elif mode == "figure_chart":
        instruction = (
            "Parse the figure. First extract any numeric series as a two-column table (x,y). "
            "Then summarize the chart in 2 sentences. Output the table, then a line '---', then the summary."
        )
    elif mode == "find_ref":
        key = (find_term or "").strip() or "Total"
        instruction = f"Locate <|ref|>{key}<|/ref|> in the image."
    elif mode == "layout_map":
        instruction = (
            'Return a JSON array of blocks with fields {"type":["title","paragraph","table","figure"],'
            '"box":[x1,y1,x2,y2]}. Do not include any text content.'
        )
    elif mode == "pii_redact":
        instruction = (
            'Find all occurrences of emails, phone numbers, postal addresses, and IBANs. '
            'Return a JSON array of objects {label, text, box:[x1,y1,x2,y2]}.'
        )
    elif mode == "multilingual":
        instruction = "Free OCR. Detect the language automatically and output in the same script."
    elif mode == "describe":
        instruction = "Describe this image. Focus on visible key elements."
    elif mode == "freeform":
        instruction = user_prompt.strip() if user_prompt else "OCR this image."
    else:
        instruction = "OCR this image."

    if include_caption and mode not in {"describe"}:
        instruction = instruction + "\nThen add a one-paragraph description of the image."

    parts.append(instruction)
    return "\n".join(parts)

# -----------------------------
# Grounding parser
# -----------------------------
# Match a full detection block and capture the coordinates as the entire list expression
# Examples of captured coords (including outer brackets):
#  - [[312, 339, 480, 681]]
#  - [[504, 700, 625, 910], [771, 570, 996, 996]]
#  - [[110, 310, 255, 800], [312, 343, 479, 680], ...]
# Using a greedy bracket capture ensures we include all inner lists up to the last ']' before </|det|>
DET_BLOCK = re.compile(
    r"<\|ref\|>(?P<label>.*?)<\|/ref\|>\s*<\|det\|>\s*(?P<coords>\[.*\])\s*<\|/det\|>",
    re.DOTALL,
)

def clean_grounding_text(text: str) -> str:
    """Remove grounding tags from text for display, keeping labels"""
    # Replace <|ref|>label<|/ref|><|det|>[...any nested lists...]<|/det|> with just the label
    cleaned = re.sub(
        r"<\|ref\|>(.*?)<\|/ref\|>\s*<\|det\|>\s*\[.*\]\s*<\|/det\|>",
        r"\1",
        text,
        flags=re.DOTALL,
    )
    # Also remove any standalone grounding tags
    cleaned = re.sub(r"<\|grounding\|>", "", cleaned)
    return cleaned.strip()

def parse_detections(text: str, image_width: int, image_height: int) -> List[Dict[str, Any]]:
    """Parse grounding boxes from text and scale from 0-999 normalized coords to actual image dimensions
    
    Handles both single and multiple bounding boxes:
    - Single: <|ref|>label<|/ref|><|det|>[[x1,y1,x2,y2]]<|/det|>
    - Multiple: <|ref|>label<|/ref|><|det|>[[x1,y1,x2,y2], [x1,y1,x2,y2], ...]<|/det|>
    """
    boxes: List[Dict[str, Any]] = []
    for m in DET_BLOCK.finditer(text or ""):
        label = m.group("label").strip()
        coords_str = m.group("coords").strip()

        print(f"🔍 DEBUG: Found detection for '{label}'")
        print(f"📦 Raw coords string (with brackets): {coords_str}")

        try:
            import ast

            # Parse the full bracket expression directly (handles single and multiple)
            parsed = ast.literal_eval(coords_str)

            # Normalize to a list of lists
            if (
                isinstance(parsed, list)
                and len(parsed) == 4
                and all(isinstance(n, (int, float)) for n in parsed)
            ):
                # Single box provided as [x1,y1,x2,y2]
                box_coords = [parsed]
                print("📦 Single box (flat list) detected")
            elif isinstance(parsed, list):
                box_coords = parsed
                print(f"📦 Boxes detected: {len(box_coords)}")
            else:
                raise ValueError("Unsupported coords structure")

            # Process each box
            for idx, box in enumerate(box_coords):
                if isinstance(box, (list, tuple)) and len(box) >= 4:
                    x1 = int(float(box[0]) / 999 * image_width)
                    y1 = int(float(box[1]) / 999 * image_height)
                    x2 = int(float(box[2]) / 999 * image_width)
                    y2 = int(float(box[3]) / 999 * image_height)
                    print(f"  Box {idx+1}: {box} → [{x1}, {y1}, {x2}, {y2}]")
                    boxes.append({"label": label, "box": [x1, y1, x2, y2]})
                else:
                    print(f"  ⚠️ Skipping invalid box: {box}")
        except Exception as e:
            print(f"❌ Parsing failed: {e}")
            continue
    
    print(f"🎯 Total boxes parsed: {len(boxes)}")
    return boxes

# -----------------------------
# Routes
# -----------------------------
@app.get("/")
async def root():
    return {"message": "DeepSeek-OCR API is running! 🚀", "docs": "/docs"}

@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/api/ocr")
async def ocr_inference(
    image: UploadFile = File(...),
    mode: str = Form("plain_ocr"),
    prompt: str = Form(""),
    grounding: bool = Form(False),
    include_caption: bool = Form(False),
    find_term: Optional[str] = Form(None),
    schema: Optional[str] = Form(None),
    base_size: int = Form(1024),
    image_size: int = Form(640),
    crop_mode: bool = Form(True),
    test_compress: bool = Form(False),
):
    """
    Perform OCR inference on uploaded image
    
    - **image**: Image file to process
    - **mode**: OCR mode (plain_ocr, markdown, tables_csv, etc.)
    - **prompt**: Custom prompt for freeform mode
    - **grounding**: Enable grounding boxes
    - **include_caption**: Add image description
    - **find_term**: Term to find (for find_ref mode)
    - **schema**: JSON schema (for kv_json mode)
    - **base_size**: Base processing size
    - **image_size**: Image size parameter
    - **crop_mode**: Enable crop mode
    - **test_compress**: Test compression
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    # Build prompt
    prompt_text = build_prompt(
        mode=mode,
        user_prompt=prompt,
        grounding=grounding,
        find_term=find_term,
        schema=schema,
        include_caption=include_caption,
    )
    
    tmp_img = None
    out_dir = None
    try:
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            content = await image.read()
            tmp.write(content)
            tmp_img = tmp.name
        
        # Get original dimensions
        try:
            with Image.open(tmp_img) as im:
                orig_w, orig_h = im.size
        except Exception:
            orig_w = orig_h = None
        
        out_dir = tempfile.mkdtemp(prefix="dsocr_")
        
        # Run inference
        res = model.infer(
            tokenizer,
            prompt=prompt_text,
            image_file=tmp_img,
            output_path=out_dir,
            base_size=base_size,
            image_size=image_size,
            crop_mode=crop_mode,
            save_results=False,
            test_compress=test_compress,
            eval_mode=True,
        )
        
        # Normalize response
        if isinstance(res, str):
            text = res.strip()
        elif isinstance(res, dict) and "text" in res:
            text = str(res["text"]).strip()
        elif isinstance(res, (list, tuple)):
            text = "\n".join(map(str, res)).strip()
        else:
            text = ""
        
        # Fallback: check output file
        if not text:
            mmd = os.path.join(out_dir, "result.mmd")
            if os.path.exists(mmd):
                with open(mmd, "r", encoding="utf-8") as fh:
                    text = fh.read().strip()
        if not text:
            text = "No text returned by model."
        
        # Parse grounding boxes with proper coordinate scaling
        boxes = parse_detections(text, orig_w or 1, orig_h or 1) if ("<|det|>" in text or "<|ref|>" in text) else []
        
        # Clean grounding tags from display text, but keep the labels
        display_text = clean_grounding_text(text) if ("<|ref|>" in text or "<|grounding|>" in text) else text
        
        # If display text is empty after cleaning but we have boxes, show the labels
        if not display_text and boxes:
            display_text = ", ".join([b["label"] for b in boxes])
        
        return JSONResponse({
            "success": True,
            "text": display_text,
            "raw_text": text,  # Include raw model output for debugging
            "boxes": boxes,
            "image_dims": {"w": orig_w, "h": orig_h},
            "metadata": {
                "mode": mode,
                "grounding": grounding or (mode in {"find_ref","layout_map","pii_redact"}),
                "base_size": base_size,
                "image_size": image_size,
                "crop_mode": crop_mode
            }
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")
    
    finally:
        if tmp_img:
            try:
                os.remove(tmp_img)
            except Exception:
                pass
        if out_dir:
            shutil.rmtree(out_dir, ignore_errors=True)

@app.post("/api/ocr/pdf")
async def ocr_pdf(
    pdf: UploadFile = File(...),
    mode: str = Form("plain_ocr"),
    prompt: str = Form(""),
    grounding: bool = Form(False),
    include_caption: bool = Form(False),
    find_term: Optional[str] = Form(None),
    schema: Optional[str] = Form(None),
    base_size: int = Form(1024),
    image_size: int = Form(640),
    crop_mode: bool = Form(True),
    max_pages: int = Form(10),
):
    """
    Perform OCR inference on uploaded PDF file
    
    - **pdf**: PDF file to process
    - **mode**: OCR mode (plain_ocr, markdown, tables_csv, etc.)
    - **prompt**: Custom prompt for freeform mode
    - **grounding**: Enable grounding boxes
    - **include_caption**: Add image description
    - **find_term**: Term to find (for find_ref mode)
    - **schema**: JSON schema (for kv_json mode)
    - **base_size**: Base processing size
    - **image_size**: Image size parameter
    - **crop_mode**: Enable crop mode
    - **max_pages**: Maximum pages to process (default: 10)
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    tmp_pdf = None
    results = []
    
    try:
        # Save uploaded PDF
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await pdf.read()
            tmp.write(content)
            tmp_pdf = tmp.name
        
        # Convert PDF to images
        print(f"📄 Converting PDF to images...")
        images = convert_from_path(tmp_pdf, dpi=200)
        total_pages = len(images)
        pages_to_process = min(total_pages, max_pages)
        
        print(f"📊 Processing {pages_to_process} of {total_pages} pages...")
        
        # Process each page
        for page_num, image in enumerate(images[:pages_to_process], 1):
            print(f"🔍 Processing page {page_num}/{pages_to_process}...")
            
            # Build prompt
            prompt_text = build_prompt(
                mode=mode,
                user_prompt=prompt,
                grounding=grounding,
                find_term=find_term,
                schema=schema,
                include_caption=include_caption,
            )
            
            # Get image dimensions
            orig_w, orig_h = image.size
            
            # Save page as temporary image
            tmp_page = None
            out_dir = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                    image.save(tmp.name)
                    tmp_page = tmp.name
                
                out_dir = tempfile.mkdtemp(prefix="dsocr_page_")
                
                # Run inference using model.infer (same as image OCR)
                res = model.infer(
                    tokenizer,
                    prompt=prompt_text,
                    image_file=tmp_page,
                    output_path=out_dir,
                    base_size=base_size,
                    image_size=image_size,
                    crop_mode=crop_mode,
                    save_results=False,
                    test_compress=False,
                    eval_mode=True,
                )
                
                # Normalize response (same as image OCR)
                if isinstance(res, str):
                    text = res.strip()
                elif isinstance(res, dict) and "text" in res:
                    text = str(res["text"]).strip()
                elif isinstance(res, (list, tuple)):
                    text = "\n".join(map(str, res)).strip()
                else:
                    text = ""
                
                # Parse grounding boxes if needed
                boxes = []
                display_text = text
                if grounding or (mode in {"find_ref", "layout_map", "pii_redact"}):
                    boxes = parse_detections(text, orig_w, orig_h)
                    display_text = clean_grounding_text(text)
                
                results.append({
                    "page": page_num,
                    "text": display_text,
                    "raw_text": text,
                    "boxes": boxes,
                    "dimensions": {"w": orig_w, "h": orig_h}
                })
                
            finally:
                # Clean up temporary files
                if tmp_page and os.path.exists(tmp_page):
                    os.unlink(tmp_page)
                if out_dir and os.path.exists(out_dir):
                    shutil.rmtree(out_dir, ignore_errors=True)
        
        return JSONResponse({
            "success": True,
            "total_pages": total_pages,
            "processed_pages": pages_to_process,
            "results": results,
            "metadata": {
                "mode": mode,
                "grounding": grounding or (mode in {"find_ref","layout_map","pii_redact"}),
                "base_size": base_size,
                "image_size": image_size,
                "crop_mode": crop_mode
            }
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")
    
    finally:
        if tmp_pdf:
            try:
                os.remove(tmp_pdf)
            except Exception:
                pass

@app.post("/api/ocr/pdf/batch")
async def ocr_pdf_batch(
    pdf: UploadFile = File(...),
    mode: str = Form("plain_ocr"),
    prompt: str = Form(""),
    grounding: bool = Form(False),
    include_caption: bool = Form(False),
    find_term: Optional[str] = Form(None),
    schema: Optional[str] = Form(None),
    base_size: int = Form(1024),
    image_size: int = Form(640),
    crop_mode: bool = Form(True),
    max_pages: int = Form(1000),
    batch_size: int = Form(16),
    dpi: int = Form(200),
):
    """
    Optimized batch OCR processing for PDF files
    
    - **pdf**: PDF file to process
    - **mode**: OCR mode (plain_ocr, markdown, tables_csv, etc.)
    - **batch_size**: Number of pages to process in parallel (default: 4, adjust based on VRAM)
    - **max_pages**: Maximum pages to process (default: 50)
    - **dpi**: DPI for PDF to image conversion (default: 200, higher = better quality but slower)
    - Other parameters same as /api/ocr/pdf
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    tmp_pdf = None
    tmp_pages = []
    
    try:
        # Save uploaded PDF
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await pdf.read()
            tmp.write(content)
            tmp_pdf = tmp.name
        
        # Convert PDF to images
        print(f"📄 Converting PDF to images (DPI={dpi})...")
        images = convert_from_path(tmp_pdf, dpi=dpi)
        total_pages = len(images)
        pages_to_process = min(total_pages, max_pages)
        
        print(f"📊 Processing {pages_to_process} of {total_pages} pages in batches of {batch_size}...")
        
        # Build prompt once
        prompt_text = build_prompt(
            mode=mode,
            user_prompt=prompt,
            grounding=grounding,
            find_term=find_term,
            schema=schema,
            include_caption=include_caption,
        )
        
        results = []
        
        # Process in batches
        for batch_start in range(0, pages_to_process, batch_size):
            batch_end = min(batch_start + batch_size, pages_to_process)
            batch_images = images[batch_start:batch_end]
            
            print(f"🔍 Processing batch: pages {batch_start+1}-{batch_end}/{pages_to_process}...")
            
            # Save batch images temporarily
            batch_tmp_files = []
            batch_out_dirs = []
            batch_dimensions = []
            
            for image in batch_images:
                orig_w, orig_h = image.size
                batch_dimensions.append((orig_w, orig_h))
                
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                    image.save(tmp.name)
                    batch_tmp_files.append(tmp.name)
                
                out_dir = tempfile.mkdtemp(prefix="dsocr_batch_")
                batch_out_dirs.append(out_dir)
            
            # Process batch
            try:
                batch_results = []
                
                # Process each image in the batch
                # Note: model.infer doesn't support true batch processing
                # but processing sequentially with optimized model is still faster
                for idx, (tmp_file, out_dir, (orig_w, orig_h)) in enumerate(
                    zip(batch_tmp_files, batch_out_dirs, batch_dimensions)
                ):
                    page_num = batch_start + idx + 1
                    
                    res = model.infer(
                        tokenizer,
                        prompt=prompt_text,
                        image_file=tmp_file,
                        output_path=out_dir,
                        base_size=base_size,
                        image_size=image_size,
                        crop_mode=crop_mode,
                        save_results=False,
                        test_compress=False,
                        eval_mode=True,
                    )
                    
                    # Normalize response
                    if isinstance(res, str):
                        text = res.strip()
                    elif isinstance(res, dict) and "text" in res:
                        text = str(res["text"]).strip()
                    elif isinstance(res, (list, tuple)):
                        text = "\n".join(map(str, res)).strip()
                    else:
                        text = ""
                    
                    # Parse grounding boxes if needed
                    boxes = []
                    display_text = text
                    if grounding or (mode in {"find_ref", "layout_map", "pii_redact"}):
                        boxes = parse_detections(text, orig_w, orig_h)
                        display_text = clean_grounding_text(text)
                    
                    batch_results.append({
                        "page": page_num,
                        "text": display_text,
                        "raw_text": text,
                        "boxes": boxes,
                        "dimensions": {"w": orig_w, "h": orig_h}
                    })
                
                results.extend(batch_results)
                print(f"✅ Batch completed: {batch_end}/{pages_to_process} pages processed")
                
            finally:
                # Clean up batch temporary files
                for tmp_file in batch_tmp_files:
                    if os.path.exists(tmp_file):
                        os.unlink(tmp_file)
                for out_dir in batch_out_dirs:
                    if os.path.exists(out_dir):
                        shutil.rmtree(out_dir, ignore_errors=True)
        
        return JSONResponse({
            "success": True,
            "total_pages": total_pages,
            "processed_pages": pages_to_process,
            "results": results,
            "metadata": {
                "mode": mode,
                "grounding": grounding or (mode in {"find_ref","layout_map","pii_redact"}),
                "base_size": base_size,
                "image_size": image_size,
                "crop_mode": crop_mode,
                "batch_size": batch_size,
                "dpi": dpi,
                "optimization": "BFloat16 + Batch Processing" + (" + BetterTransformer" if BETTERTRANSFORMER_AVAILABLE else "")
            }
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")
    
    finally:
        if tmp_pdf:
            try:
                os.remove(tmp_pdf)
            except Exception:
                pass

if __name__ == "__main__":
    host = env_config("API_HOST", default="0.0.0.0")
    port = env_config("API_PORT", default=9000, cast=int)
    uvicorn.run(app, host=host, port=port)
