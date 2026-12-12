import asyncio
import concurrent.futures
import io
import os
import sys
import time
import urllib.request
import zipfile
from typing import List, Tuple
from urllib.parse import urljoin

import cv2
import numpy as np
import requests
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field
from pythainlp.tokenize import word_tokenize

# ==========================================
# 1. กำหนดโครงสร้างผลลัพธ์ JSON (Structured Output)
# ==========================================
class SpeechBubble(BaseModel):
    page_index: int = Field(description="ลำดับของภาพในชุดนี้ เริ่มจาก 0")
    box_2d: List[int] = Field(
        description="พิกัดกล่องข้อความ [ymin, xmin, ymax, xmax] ในสเกล 0 ถึง 1000"
    )
    speaker: str = Field(description="ชื่อหรือบทบาทผู้พูด เช่น พระเอก, หญิงสาว, คำบรรยาย, ไม่ระบุ")
    bubble_type: str = Field(
        description="ลักษณะกรอบ เช่น speech (พูดปกติ), thought (คิดในใจ), shout (ตะโกน), narration (กรอบบรรยาย)"
    )
    original_text: str = Field(description="ข้อความต้นฉบับที่อ่านได้")
    thai_translation: str = Field(
        description="คำแปลภาษาไทยที่เป็นธรรมชาติ ตรงบริบท อารมณ์ และสรรพนามตามสมุดศัพท์"
    )


class GlossaryEntry(BaseModel):
    character_or_term: str = Field(description="ชื่อตัวละคร หรือคำศัพท์เฉพาะในเรื่อง")
    thai_name_or_rule: str = Field(
        description="คำเรียกภาษาไทย + กฎสรรพนามที่ใช้กับคู่สนทนา (เช่น เรียกตัวเองว่า 'ผม', เรียกรุ่นพี่ว่า 'รุ่นพี่')"
    )


class BatchTranslationResult(BaseModel):
    bubbles: List[SpeechBubble] = Field(
        description="รายการกล่องคำพูดทั้งหมดที่ตรวจพบในภาพชุดนี้ (ข้ามเสียงเอฟเฟกต์ SFX เล็กๆ ที่ไม่จำเป็น)"
    )
    updated_summary: str = Field(
        description="สรุปเหตุการณ์ล่าสุดของเรื่องแบบกระชับ 2-4 บรรทัด เพื่อส่งต่อให้ชุดถัดไปเข้าใจบริบท"
    )
    new_or_updated_glossary: List[GlossaryEntry] = Field(
        description="ตัวละครใหม่หรือการกำหนดสรรพนามใหม่ที่พบในภาพชุดนี้"
    )


# ==========================================
# 2. ระบบจัดการฟอนต์ภาษาไทยอัตโนมัติ
# ==========================================
FONT_DIR = "fonts"
DEFAULT_FONT_PATH = os.path.join(FONT_DIR, "Prompt-SemiBold.ttf")
FONT_URL = "https://raw.githubusercontent.com/google/fonts/main/ofl/prompt/Prompt-SemiBold.ttf"


def ensure_thai_font(uploaded_font_bytes: bytes | None = None) -> str:
    """ตรวจสอบและเตรียมฟอนต์ไทย (ใช้ฟอนต์ที่อัปโหลด > โหลด Prompt > ฟอนต์ระบบ Windows)"""
    os.makedirs(FONT_DIR, exist_ok=True)

    if uploaded_font_bytes is not None:
        custom_path = os.path.join(FONT_DIR, "custom_uploaded_font.ttf")
        with open(custom_path, "wb") as f:
            f.write(uploaded_font_bytes)
        return custom_path

    if os.path.exists(DEFAULT_FONT_PATH) and os.path.getsize(DEFAULT_FONT_PATH) > 10000:
        return DEFAULT_FONT_PATH

    try:
        urllib.request.urlretrieve(FONT_URL, DEFAULT_FONT_PATH)
        if os.path.exists(DEFAULT_FONT_PATH) and os.path.getsize(DEFAULT_FONT_PATH) > 10000:
            return DEFAULT_FONT_PATH
    except Exception:
        pass

    # Fallback ไปยังฟอนต์มาตรฐานของ Windows
    for win_font in [
        "C:/Windows/Fonts/leelauib.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "C:/Windows/Fonts/angsab.ttf",
    ]:
        if os.path.exists(win_font):
            return win_font

    raise FileNotFoundError(
        "ไม่พบฟอนต์ภาษาไทย กรุณาอัปโหลดไฟล์ฟอนต์ .ttf ที่แถบด้านซ้าย (Sidebar)"
    )


# ==========================================
# 3. ระบบดึงภาพจากเว็บ (Playwright + Fallback)
# ==========================================
def _playwright_scrape_worker(url: str, max_scrolls: int, min_width: int) -> List[bytes]:
    """รัน Playwright แยก Thread เพื่อไม่ให้ชนกับ Event Loop ของ Streamlit บน Windows"""
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

    from playwright.sync_api import sync_playwright

    images_bytes: List[bytes] = []
    seen_urls = set()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/128.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 1800},
        )
        page = context.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(2000)

        # เลื่อนหน้าจอทีละช่วงเพื่อกระตุ้น Lazy Load ให้โหลดรูปการ์ตูนครบทุกแผ่น
        for _ in range(max_scrolls):
            prev_height = page.evaluate("document.body.scrollHeight")
            page.evaluate("window.scrollBy(0, 1400)")
            page.wait_for_timeout(450)
            at_bottom = page.evaluate(
                "(window.innerHeight + window.scrollY) >= document.body.scrollHeight - 50"
            )
            new_height = page.evaluate("document.body.scrollHeight")
            if at_bottom and new_height == prev_height:
                break

        page.wait_for_timeout(1200)

        # ดึงรายการ URL ภาพที่มีขนาดใหญ่พอจะเป็นหน้าการ์ตูน (คัดไอคอน/แบนเนอร์ออก)
        img_urls = page.evaluate(
            """(minW) => {
                const imgs = Array.from(document.querySelectorAll('img'));
                return imgs
                    .filter(img => {
                        const w = img.naturalWidth || img.width || 0;
                        const h = img.naturalHeight || img.height || 0;
                        return w >= minW && h >= 250;
                    })
                    .map(img => img.currentSrc || img.src || img.getAttribute('data-src') || '')
                    .filter(src => src.startsWith('http'));
            }""",
            min_width,
        )

        # ดาวน์โหลดภาพผ่าน Session ของเบราว์เซอร์เพื่อพก Cookie และ Referer ไปด้วย
        for img_url in img_urls:
            if img_url in seen_urls:
                continue
            seen_urls.add(img_url)
            try:
                resp = context.request.get(img_url, headers={"Referer": url}, timeout=20000)
                if resp.ok:
                    data = resp.body()
                    # ตรวจสอบว่าเป็นภาพจริงและเปิดได้
                    with Image.open(io.BytesIO(data)) as im:
                        if im.width >= min_width and im.height >= 250:
                            images_bytes.append(data)
            except Exception:
                continue

        browser.close()

    return images_bytes


def scrape_images_from_url(url: str, max_scrolls: int = 40, min_width: int = 380) -> Tuple[List[Image.Image], str]:
    """ดึงภาพการ์ตูนจาก URL โดยใช้ Playwright เป็นหลัก และสลับไปใช้ BeautifulSoup หากไม่มี Playwright"""
    raw_images: List[bytes] = []
    method_used = ""

    try:
        import playwright  # noqa: F401

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_playwright_scrape_worker, url, max_scrolls, min_width)
            raw_images = future.result(timeout=180)
        method_used = "Playwright (Auto-Scroll)"
    except ImportError:
        method_used = "Requests + BeautifulSoup (Fallback)"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
            ),
            "Referer": url,
        }
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        seen = set()
        for img in soup.find_all("img"):
            src = img.get("data-src") or img.get("data-lazy-src") or img.get("src")
            if not src:
                continue
            full_url = urljoin(url, src.strip())
            if full_url in seen or not full_url.startswith("http"):
                continue
            seen.add(full_url)
            try:
                r = requests.get(full_url, headers=headers, timeout=15)
                if r.ok:
                    with Image.open(io.BytesIO(r.content)) as im:
                        if im.width >= min_width and im.height >= 250:
                            raw_images.append(r.content)
            except Exception:
                continue

    pil_images = []
    for b in raw_images:
        try:
            pil_images.append(Image.open(io.BytesIO(b)).convert("RGB"))
        except Exception:
            continue

    return pil_images, method_used


# ==========================================
# 4. ระบบหั่นภาพเว็บตูนตามช่องว่าง (Smart Slicer)
# ==========================================
def smart_slice_image(img: Image.Image, max_height: int = 2200) -> List[Image.Image]:
    """หั่นภาพแนวตั้งยาวๆ โดยเลือกจุดตัดที่แถวสีเรียบที่สุด (ช่องว่างระหว่างช่องภาพ)"""
    w, h = img.size
    if h <= max_height:
        return [img]

    gray = np.array(img.convert("L"))
    slices: List[Image.Image] = []
    y_start = 0

    while y_start < h:
        if h - y_start <= max_height:
            slices.append(img.crop((0, y_start, w, h)))
            break

        target_y = y_start + max_height
        search_top = max(y_start + int(max_height * 0.65), target_y - 300)
        search_bottom = min(h - 1, target_y + 150)

        # หาแถวพิกเซลที่มีค่าเบี่ยงเบนมาตรฐาน (Standard Deviation) ต่ำสุด = ช่องว่างสีล้วน
        row_stds = np.std(gray[search_top:search_bottom, :], axis=1)
        best_offset = int(np.argmin(row_stds))
        cut_y = search_top + best_offset

        slices.append(img.crop((0, y_start, w, cut_y)))
        y_start = cut_y

    return slices


# ==========================================
# 5. ระบบคลีนตัวอักษร (Smart Cleaning / Inpainting)
# ==========================================
def estimate_bg_color(roi_rgb: np.ndarray) -> Tuple[int, int, int]:
    """ประเมินสีพื้นหลังของกล่องคำพูดจากพิกเซลบริเวณขอบด้านในของกรอบ"""
    h, w, _ = roi_rgb.shape
    border_pixels = np.concatenate(
        [
            roi_rgb[0:max(2, h // 10), :, :].reshape(-1, 3),
            roi_rgb[h - max(2, h // 10) : h, :, :].reshape(-1, 3),
            roi_rgb[:, 0:max(2, w // 10), :].reshape(-1, 3),
            roi_rgb[:, w - max(2, w // 10) : w, :].reshape(-1, 3),
        ],
        axis=0,
    )
    median_color = np.median(border_pixels, axis=0)
    return int(median_color[0]), int(median_color[1]), int(median_color[2])


def clean_bubble(
    img_np: np.ndarray,
    box_px: Tuple[int, int, int, int],
    mode: str = "smart_inpaint",
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """ลบตัวอักษรเดิมภายในพิกัดกล่องคำพูด พร้อมคืนค่าสีพื้นหลังเพื่อเลือกสีฟอนต์ที่ตัดกัน"""
    x1, y1, x2, y2 = box_px
    roi = img_np[y1:y2, x1:x2]
    if roi.size == 0:
        return img_np, (255, 255, 255)

    bg_color = estimate_bg_color(roi)
    h, w, _ = roi.shape

    if mode == "clean_fill":
        # ถมสีพื้นหลังแบบกรอบโค้งมน (เหมาะกับมังงะขาว-ดำ สะอาด 100%)
        mask = np.zeros((h, w), dtype=np.uint8)
        pad_x = max(1, int(w * 0.03))
        pad_y = max(1, int(h * 0.03))
        cv2.ellipse(
            mask,
            center=(w // 2, h // 2),
            axes=(max(1, (w // 2) - pad_x), max(1, (h // 2) - pad_y)),
            angle=0,
            startAngle=0,
            endAngle=360,
            color=255,
            thickness=-1,
        )
        # เกลี่ยขอบเล็กน้อยไม่ให้ดูแข็ง
        mask_blur = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255.0
        mask_3ch = np.stack([mask_blur] * 3, axis=-1)
        bg_layer = np.full_like(roi, bg_color, dtype=np.uint8)
        blended = (roi * (1 - mask_3ch) + bg_layer * mask_3ch).astype(np.uint8)
        img_np[y1:y2, x1:x2] = blended
    else:
        # Smart Inpaint: ตรวจจับเฉพาะพิกเซลที่สีต่างจากพื้นหลัง (ตัวอักษร) แล้วเกลี่ยพื้นหลังทับ
        diff = np.linalg.norm(roi.astype(np.float32) - np.array(bg_color, dtype=np.float32), axis=2)
        text_mask = (diff > 38).astype(np.uint8) * 255

        # เว้นขอบนอกไว้ 2px เพื่อไม่ให้เผลอลบเส้นขอบกล่องคำพูด
        if h > 10 and w > 10:
            text_mask[:2, :] = 0
            text_mask[-2:, :] = 0
            text_mask[:, :2] = 0
            text_mask[:, -2:] = 0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        text_mask = cv2.dilate(text_mask, kernel, iterations=2)

        # ถ้าพื้นที่ตัวอักษรกินเกือบทั้งกรอบ ให้ใช้ Inpaint ควบคู่การเกลี่ย
        inpainted = cv2.inpaint(roi, text_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        img_np[y1:y2, x1:x2] = inpainted

    return img_np, bg_color


# ==========================================
# 6. ระบบตัดคำไทยและวางข้อความ (Thai Typesetting)
# ==========================================
def wrap_thai_text(
    text: str, font: ImageFont.FreeTypeFont, max_width: int, draw: ImageDraw.ImageDraw
) -> List[str]:
    """ตัดคำภาษาไทยด้วย PyThaiNLP เพื่อไม่ให้คำขาดกลางคำเวลาขึ้นบรรทัดใหม่"""
    if not text.strip():
        return []

    paragraphs = text.strip().split("\n")
    lines: List[str] = []

    for para in paragraphs:
        tokens = word_tokenize(para, engine="newmm", keep_whitespace=True)
        current_line = ""

        for token in tokens:
            test_line = current_line + token
            bbox = draw.textbbox((0, 0), test_line, font=font)
            line_w = bbox[2] - bbox[0]

            if line_w <= max_width or not current_line:
                current_line = test_line
            else:
                lines.append(current_line.strip())
                current_line = token.lstrip()

        if current_line.strip():
            lines.append(current_line.strip())

    return lines


def draw_thai_in_box(
    img_pil: Image.Image,
    box_px: Tuple[int, int, int, int],
    text: str,
    bg_color: Tuple[int, int, int],
    font_path: str,
    bubble_type: str = "speech",
) -> Image.Image:
    """ปรับขนาดฟอนต์อัตโนมัติ (Auto-Fit) และวางข้อความไทยกึ่งกลางกล่องคำพูด"""
    if not text.strip():
        return img_pil

    draw = ImageDraw.Draw(img_pil)
    x1, y1, x2, y2 = box_px
    box_w = max(20, x2 - x1)
    box_h = max(20, y2 - y1)

    usable_w = int(box_w * 0.90)
    usable_h = int(box_h * 0.90)

    # เลือกสีตัวอักษรและสีขอบให้ตัดกับพื้นหลังอัตโนมัติ
    luminance = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]
    if luminance > 135:
        text_color = (18, 18, 18)
        stroke_color = (255, 255, 255)
    else:
        text_color = (248, 248, 248)
        stroke_color = (15, 15, 15)

    # ขยายขนาดฟอนต์ตั้งต้นขึ้นเล็กน้อยถ้าเป็นกรอบตะโกน
    max_font = min(44, max(16, int(box_w * 0.26)))
    if bubble_type == "shout":
        max_font = min(50, int(max_font * 1.15))
    min_font = 11

    chosen_font = ImageFont.truetype(font_path, min_font)
    chosen_lines = [text]
    line_spacing_ratio = 1.32

    for size in range(max_font, min_font - 1, -2):
        font = ImageFont.truetype(font_path, size)
        lines = wrap_thai_text(text, font, usable_w, draw)
        if not lines:
            continue

        line_h = int(size * line_spacing_ratio)
        total_h = len(lines) * line_h

        # เช็กว่าทุกบรรทัดไม่ล้นความกว้างและไม่ล้นความสูง
        max_line_w = max(
            (draw.textbbox((0, 0), ln, font=font)[2] - draw.textbbox((0, 0), ln, font=font)[0])
            for ln in lines
        )
        if total_h <= usable_h and max_line_w <= usable_w * 1.05:
            chosen_font = font
            chosen_lines = lines
            break

    font_size = chosen_font.size
    line_h = int(font_size * line_spacing_ratio)
    total_block_h = len(chosen_lines) * line_h
    start_y = y1 + (box_h - total_block_h) // 2

    stroke_w = 2 if font_size >= 18 else 1

    for idx, line in enumerate(chosen_lines):
        bbox = draw.textbbox((0, 0), line, font=chosen_font)
        line_w = bbox[2] - bbox[0]
        text_x = x1 + (box_w - line_w) // 2
        text_y = start_y + idx * line_h

        draw.text(
            (text_x, text_y),
            line,
            font=chosen_font,
            fill=text_color,
            stroke_width=stroke_w,
            stroke_fill=stroke_color,
        )

    return img_pil


# ==========================================
# 7. ระบบเรียก Gemini API (Vision + Rolling Context)
# ==========================================
def translate_batch_with_gemini(
    client: genai.Client,
    model_name: str,
    batch_images: List[Image.Image],
    comic_style: str,
    user_context_note: str,
    running_summary: str,
    glossary: dict,
) -> BatchTranslationResult:
    """ส่งภาพเป็นชุดให้ Gemini วิเคราะห์พิกัด + แปลภาษาไทยพร้อมรักษาบริบท"""
    glossary_text = (
        "\n".join([f"- {k}: {v}" for k, v in glossary.items()])
        if glossary
        else "(ยังไม่มีข้อมูลตัวละคร ให้ตั้งชื่อและกำหนดสรรพนามให้เหมาะกับบริบทภาพ)"
    )

    system_prompt = f"""คุณคือนักแปลการ์ตูนมืออาชีพชาวไทยที่เชี่ยวชาญการแปล {comic_style}
หน้าที่ของคุณคือดูภาพการ์ตูนที่ส่งมาเป็นชุดตามลำดับ หาพิกัดกล่องคำพูดทั้งหมด และแปลเป็นภาษาไทยที่อ่านลื่นไหล เป็นธรรมชาติเหมือนนักแปลสำนักพิมพ์

### กฎเหล็กการแปลให้เข้าใจบริบท:
1. **วิเคราะห์ภาพก่อนแปล:** ดูสีหน้า เพศ วัย ความสัมพันธ์ และอารมณ์ของตัวละครในช่องภาพ เพื่อเลือกสรรพนาม (เช่น กู/มึง, ฉัน/นาย, ผม/คุณ, ข้า/เจ้า, พี่/หนู) และคำลงท้ายให้ตรงกับตัวละครนั้นๆ
2. **ยึดความต่อเนื่องตามสมุดศัพท์ (Glossary):** ห้ามเปลี่ยนสรรพนามของคู่สนทนาเดิมไปมาโดยไม่มีเหตุผล
3. **ตีความตามลักษณะกรอบ:**
   - กรอบคำพูดปกติ (`speech`): ภาษาพูดธรรมชาติ กระชับ อ่านจบในสายตาเดียว
   - กรอบคิดในใจ (`thought`): น้ำเสียงเป็นกันเองหรือรำพึงกับตัวเอง
   - กรอบตะโกน/หนามแหลม (`shout`): ใช้อารมณ์รุนแรง กระชับ มีพลัง
   - กรอบสี่เหลี่ยมบรรยาย (`narration`): ใช้ภาษาเขียนหรือภาษาเล่าเรื่องที่สละสลวย
4. **ความกระชับ:** พยายามแปลให้สั้นกระชับพอดีกับขนาดกล่องคำพูด หลีกเลี่ยงการแปลเยิ่นเย้อจนล้นกรอบ
5. **พิกัด `box_2d`:** ระบุพิกัด `[ymin, xmin, ymax, xmax]` ในสเกล 0-1000 ให้ครอบคลุมเฉพาะ **"พื้นที่ข้อความด้านในกล่องคำพูด"** อย่างแม่นยำ (ไม่รวมขอบนอกที่ไม่จำเป็น และข้ามเสียงเอฟเฟกต์ SFX เล็กๆ บนพื้นหลังเพื่อไม่ให้ภาพเละ)

### ข้อมูลตั้งต้นจากผู้ใช้:
{user_context_note if user_context_note.strip() else "แปลตามแนวเรื่องที่เห็นในภาพ"}

### เหตุการณ์ก่อนหน้านี้ (Running Summary):
{running_summary if running_summary.strip() else "เพิ่งเริ่มตอน"}

### สมุดศัพท์และสรรพนามตัวละคร (Glossary):
{glossary_text}
"""

    contents: List = [system_prompt]
    for idx, img in enumerate(batch_images):
        contents.append(f"--- ภาพลำดับที่ page_index = {idx} ---")
        contents.append(img)

    # Retry กรณีติด Rate Limit ชั่วคราว
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    response_mime_type="application/json",
                    response_schema=BatchTranslationResult,
                ),
            )
            return BatchTranslationResult.model_validate_json(response.text)
        except Exception as e:
            if attempt == 2:
                raise e
            time.sleep(3 * (attempt + 1))

    raise RuntimeError("ไม่สามารถเรียกใช้ Gemini API ได้")


# ==========================================
# 8. ส่วนหน้าจอ Streamlit UI
# ==========================================
st.set_page_config(page_title="Gemini Comic Translator", page_icon="💬", layout="wide")

st.title("💬 Gemini Comic Translator")
st.caption("สแกนพิกัด คลีนตัวอักษร และแปลการ์ตูนภาษาไทยแบบเข้าใจบริบทด้วย Gemini Vision")

# เก็บสถานะผลลัพธ์ใน Session State
if "translated_pages" not in st.session_state:
    st.session_state.translated_pages = []
if "original_pages" not in st.session_state:
    st.session_state.original_pages = []
if "running_summary" not in st.session_state:
    st.session_state.running_summary = ""
if "glossary" not in st.session_state:
    st.session_state.glossary = {}
if "bubble_logs" not in st.session_state:
    st.session_state.bubble_logs = []

# --- Sidebar ตั้งค่าทั้งหมด ---
with st.sidebar:
    st.header("⚙️ ตั้งค่าระบบ")

    api_key = st.text_input(
        "🔑 Gemini API Key",
        type="password",
        placeholder="วาง API Key ของคุณที่นี่ (AIza...)",
        help="ขอรับฟรีหรือจัดการคีย์ได้ที่ Google AI Studio",
    )

    model_name = st.selectbox(
        "🧠 โมเดล Gemini",
        options=["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite"],
        index=0,
        help="แนะนำ gemini-2.5-flash (แม่น ไว คุ้มค่า) หรือใช้ pro กับเรื่องที่บทพูดซับซ้อนมาก",
    )

    comic_style = st.selectbox(
        "📚 รูปแบบการ์ตูน",
        options=[
            "เว็บตูน / มังฮวาภาพสีแนวตั้ง (Webtoon / Manhwa)",
            "มังงะญี่ปุ่นขาว-ดำ (Manga อ่านขวาไปซ้าย)",
            "คอมมิกตะวันตก / การ์ตูนภาพสี (Western Comic)",
        ],
    )

    clean_mode_label = st.radio(
        "🧹 โหมดคลีนตัวอักษรเดิม",
        options=["Smart Inpaint (รักษาพื้นหลัง/ขอบกรอบ)", "Clean Bubble Fill (ถมสีเนียน เหมาะกับกรอบขาว)"],
        index=0,
    )
    clean_mode = "smart_inpaint" if "Smart Inpaint" in clean_mode_label else "clean_fill"

    batch_size = st.slider(
        "📦 จำนวนภาพต่อรอบ (Batch Size)",
        min_value=1,
        max_value=5,
        value=3,
        help="ส่งครั้งละ 2-3 ภาพจะช่วยให้ AI เห็นบทสนทนาต่อเนื่องข้ามช่องและแปลได้เป็นธรรมชาติขึ้น",
    )

    max_slice_height = st.slider(
        "✂️ ความสูงสูงสุดก่อนหั่นภาพ (px)",
        min_value=1400,
        max_value=3200,
        value=2200,
        step=200,
        help="สำหรับเว็บตูนภาพยาว เพื่อไม่ให้ตัวอักษรเบลอตอนส่งให้ AI อ่าน",
    )

    st.divider()
    st.subheader("🎭 บริบทตั้งต้น (ไม่บังคับ)")
    user_context_note = st.text_area(
        "แนวเรื่อง / โทนภาษา / สรรพนามที่ต้องการ",
        placeholder="เช่น แนวโรแมนติกคอมเมดี้ วัยมหาลัย พระเอกชื่อ 'คิม' พูดกวนๆ เรียกนางเอกว่า 'เธอ'",
        height=90,
    )

    uploaded_font = st.file_uploader(
        "🔤 ฟอนต์การ์ตูนส่วนตัว (.ttf / .otf)",
        type=["ttf", "otf"],
        help="ถ้าไม่อัปโหลด ระบบจะใช้ฟอนต์ Prompt ภาษาไทยให้อัตโนมัติ",
    )

    if st.button("🗑️ ล้างความจำตอนเก่า (Reset Glossary)", use_container_width=True):
        st.session_state.running_summary = ""
        st.session_state.glossary = {}
        st.success("ล้างสมุดศัพท์และเรื่องย่อแล้ว")

# --- พื้นที่รับข้อมูลหลัก ---
input_tab1, input_tab2 = st.tabs(
    ["🔗 ดึงจากลิงก์เว็บการ์ตูน (URL)", "📁 อัปโหลดรูปภาพ / ไฟล์ ZIP (กรณีเว็บติด Cloudflare)"]
)

loaded_images: List[Image.Image] = []
source_ready = False

with input_tab1:
    comic_url = st.text_input(
        "วางลิงก์ตอนการ์ตูนที่ต้องการอ่าน",
        placeholder="https://example-manga-site.com/chapter-1",
    )
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        min_img_w = st.number_input("ความกว้างภาพขั้นต่ำ (px)", value=380, step=20)
    with col_u2:
        max_scrolls = st.number_input("จำนวนครั้งการเลื่อนจอโหลดรูป", value=35, step=5)

    run_from_url = st.button("🚀 ดึงภาพจากลิงก์และเริ่มแปล", type="primary", use_container_width=True)

with input_tab2:
    uploaded_files = st.file_uploader(
        "เลือกไฟล์รูปการ์ตูนหลายไฟล์ (เรียงตามชื่อไฟล์) หรือไฟล์ .ZIP",
        type=["png", "jpg", "jpeg", "webp", "zip"],
        accept_multiple_files=True,
    )
    run_from_upload = st.button("🚀 เริ่มแปลจากไฟล์ที่อัปโหลด", type="primary", use_container_width=True)


# --- ฟังก์ชันประมวลผลหลัก ---
def run_translation_pipeline(raw_pil_images: List[Image.Image]):
    if not api_key.strip():
        st.error("กรุณากรอก **Gemini API Key** ที่แถบด้านซ้ายก่อนเริ่มทำงานครับ")
        return

    try:
        font_bytes = uploaded_font.getvalue() if uploaded_font else None
        font_path = ensure_thai_font(font_bytes)
    except Exception as e:
        st.error(f"เกิดข้อผิดพลาดเรื่องฟอนต์: {e}")
        return

    # 1. หั่นภาพยาว (Smart Slicing)
    sliced_images: List[Image.Image] = []
    for im in raw_pil_images:
        sliced_images.extend(smart_slice_image(im, max_height=max_slice_height))

    total_pages = len(sliced_images)
    st.info(f"เตรียมภาพพร้อมประมวลผลทั้งหมด **{total_pages} แผ่น** (แบ่งแปลชุดละ {batch_size} แผ่น)")

    client = genai.Client(api_key=api_key.strip())
    translated_results: List[Image.Image] = []
    all_logs = []

    progress_bar = st.progress(0)
    status_box = st.status("กำลังทำงานร่วมกับ Gemini...", expanded=True)

    running_summary = st.session_state.running_summary
    glossary = dict(st.session_state.glossary)

    for start_idx in range(0, total_pages, batch_size):
        batch = sliced_images[start_idx : start_idx + batch_size]
        end_idx = start_idx + len(batch)
        status_box.write(f"🔍 กำลังวิเคราะห์บริบทและแปลแผ่นที่ **{start_idx + 1} - {end_idx}** จาก {total_pages}...")

        try:
            result = translate_batch_with_gemini(
                client=client,
                model_name=model_name,
                batch_images=batch,
                comic_style=comic_style,
                user_context_note=user_context_note,
                running_summary=running_summary,
                glossary=glossary,
            )
        except Exception as e:
            status_box.update(label="เกิดข้อผิดพลาดระหว่างเรียก Gemini API", state="error")
            st.error(f"Error ที่แผ่น {start_idx + 1}-{end_idx}: {e}")
            break

        # อัปเดตความจำสะสม (Rolling Context)
        if result.updated_summary:
            running_summary = result.updated_summary
        for entry in result.new_or_updated_glossary:
            if entry.character_or_term.strip():
                glossary[entry.character_or_term.strip()] = entry.thai_name_or_rule.strip()

        # จัดกลุ่มกล่องคำพูดตามหน้าใน Batch นี้
        bubbles_by_page = {i: [] for i in range(len(batch))}
        for b in result.bubbles:
            if 0 <= b.page_index < len(batch) and len(b.box_2d) == 4:
                bubbles_by_page[b.page_index].append(b)

        # คลีนภาพและวางคำแปลทีละหน้า
        for local_i, orig_img in enumerate(batch):
            img_np = np.array(orig_img).copy()
            h, w, _ = img_np.shape
            page_bubbles = bubbles_by_page[local_i]

            cleaned_boxes = []
            for b in page_bubbles:
                ymin, xmin, ymax, xmax = b.box_2d
                x1 = max(0, min(w - 1, int(xmin / 1000.0 * w)))
                y1 = max(0, min(h - 1, int(ymin / 1000.0 * h)))
                x2 = max(0, min(w, int(xmax / 1000.0 * w)))
                y2 = max(0, min(h, int(ymax / 1000.0 * h)))

                if (x2 - x1) < 12 or (y2 - y1) < 12:
                    continue

                img_np, bg_color = clean_bubble(img_np, (x1, y1, x2, y2), mode=clean_mode)
                cleaned_boxes.append(((x1, y1, x2, y2), bg_color, b))

            # แปลงกลับเป็น PIL เพื่อวาดฟอนต์ไทย
            rendered_pil = Image.fromarray(img_np)
            for box_px, bg_color, b in cleaned_boxes:
                rendered_pil = draw_thai_in_box(
                    rendered_pil,
                    box_px=box_px,
                    text=b.thai_translation,
                    bg_color=bg_color,
                    font_path=font_path,
                    bubble_type=b.bubble_type,
                )
                all_logs.append(
                    {
                        "แผ่นที่": start_idx + local_i + 1,
                        "ผู้พูด": b.speaker,
                        "ประเภท": b.bubble_type,
                        "ต้นฉบับ": b.original_text,
                        "คำแปลไทย": b.thai_translation,
                    }
                )

            translated_results.append(rendered_pil)

        progress_bar.progress(min(1.0, end_idx / total_pages))

    st.session_state.original_pages = sliced_images[: len(translated_results)]
    st.session_state.translated_pages = translated_results
    st.session_state.running_summary = running_summary
    st.session_state.glossary = glossary
    st.session_state.bubble_logs = all_logs

    status_box.update(label="✅ แปลเสร็จสมบูรณ์ พร้อมอ่านได้เลย!", state="complete", expanded=False)


# --- Trigger การทำงาน ---
if run_from_url:
    if not comic_url.strip():
        st.warning("กรุณาวางลิงก์เว็บการ์ตูนก่อนครับ")
    else:
        with st.spinner("กำลังเปิดเว็บ เลื่อนจอโหลดภาพ และดึงหน้าการ์ตูน..."):
            try:
                imgs, method = scrape_images_from_url(
                    comic_url.strip(), max_scrolls=int(max_scrolls), min_width=int(min_img_w)
                )
                if not imgs:
                    st.error(
                        f"ไม่พบรูปการ์ตูนจากลิงก์นี้ (โหมดที่ใช้: {method}) "
                        "เว็บนี้อาจมีระบบป้องกันบอท (Cloudflare) แนะนำให้เซฟรูปแล้วใช้แท็บ **อัปโหลดรูปภาพ / ZIP** แทนครับ"
                    )
                else:
                    st.success(f"ดึงภาพสำเร็จ **{len(imgs)} ภาพ** ด้วย {method}")
                    run_translation_pipeline(imgs)
            except Exception as e:
                st.error(f"ดึงภาพจากลิงก์ไม่สำเร็จ: {e}")

if run_from_upload:
    if not uploaded_files:
        st.warning("กรุณาอัปโหลดรูปภาพหรือไฟล์ ZIP ก่อนครับ")
    else:
        extracted_imgs: List[Image.Image] = []
        sorted_files = sorted(uploaded_files, key=lambda f: f.name)
        for uf in sorted_files:
            if uf.name.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(uf.getvalue())) as zf:
                    names = sorted(
                        n
                        for n in zf.namelist()
                        if n.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
                        and not n.startswith("__MACOSX")
                    )
                    for name in names:
                        extracted_imgs.append(Image.open(io.BytesIO(zf.read(name))).convert("RGB"))
            else:
                extracted_imgs.append(Image.open(io.BytesIO(uf.getvalue())).convert("RGB"))

        if extracted_imgs:
            run_translation_pipeline(extracted_imgs)


# ==========================================
# 9. หน้าจออ่านการ์ตูน + สมุดความจำบริบท + ดาวน์โหลด
# ==========================================
if st.session_state.translated_pages:
    st.divider()
    st.subheader("📖 หน้าจออ่านการ์ตูน")

    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 2])
    with ctrl1:
        compare_mode = st.toggle("👀 เทียบต้นฉบับคู่ฉบับแปล (Side-by-Side)", value=False)
    with ctrl2:
        reader_width = st.slider("ปรับความกว้างหน้ากระดาษ (px)", 450, 1200, 760, 40)
    with ctrl3:
        # สร้างไฟล์ ZIP สำหรับดาวน์โหลดทั้งตอน
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for idx, page_img in enumerate(st.session_state.translated_pages, start=1):
                img_bytes = io.BytesIO()
                page_img.save(img_bytes, format="JPEG", quality=92)
                zf.writestr(f"page_{idx:03d}.jpg", img_bytes.getvalue())
        st.download_button(
            label="💾 ดาวน์โหลดตอนที่แปลแล้ว (.ZIP)",
            data=zip_buf.getvalue(),
            file_name="translated_comic.zip",
            mime="application/zip",
            use_container_width=True,
        )

    # แสดงสมุดความจำบริบทที่ Gemini เก็บไว้ (ช่วยให้ตอนถัดไปใช้คำต่อเนื่อง)
    with st.expander("🧠 สมุดความจำบริบท (Rolling Summary & Glossary) + ตารางบทแปล", expanded=False):
        st.markdown(f"**เรื่องย่อล่าสุด:** {st.session_state.running_summary}")
        if st.session_state.glossary:
            st.markdown("**สมุดศัพท์และสรรพนามตัวละคร:**")
            for k, v in st.session_state.glossary.items():
                st.markdown(f"- **{k}**: {v}")
        if st.session_state.bubble_logs:
            st.dataframe(st.session_state.bubble_logs, use_container_width=True)

    # แสดงหน้าการ์ตูนเรียงต่อกัน
    for idx, (orig_im, trans_im) in enumerate(
        zip(st.session_state.original_pages, st.session_state.translated_pages)
    ):
        if compare_mode:
            c1, c2 = st.columns(2)
            with c1:
                st.image(orig_im, caption=f"ต้นฉบับ - แผ่นที่ {idx + 1}", use_container_width=True)
            with c2:
                st.image(trans_im, caption=f"ฉบับแปลไทย - แผ่นที่ {idx + 1}", use_container_width=True)
        else:
            # จัดกึ่งกลางให้อ่านสบายตาเหมือนเว็บอ่านการ์ตูน
            left_pad, center_col, right_pad = st.columns([1, 4, 1])
            with center_col:
                st.image(trans_im, width=reader_width)
