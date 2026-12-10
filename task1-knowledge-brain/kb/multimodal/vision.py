"""Read help-center screenshots with Claude's vision, so answers hidden in images become searchable text."""

from __future__ import annotations

import base64
from typing import Literal

from pydantic import BaseModel, Field

from kb.config import settings
from kb.ingestion.fetcher import PoliteFetcher
from kb.llm import Usage, client

PROMPT_VERSION = "vision-v1"
MEDIA_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
MAX_BYTES = 4_500_000
MIN_BYTES = 3_000  # icons and spacers carry no answers

PROMPT = """This screenshot comes from the help-center article "{title}".
Text around the screenshot in the article: "{context}"

Describe what the screenshot shows that would help answer a customer's question:
- which screen or page of the product it is,
- the exact labels of menus, tabs, fields, buttons and settings that are visible,
- any values, numbered callouts or highlighted items.
Only report text you can actually read. If the image is blurry or cropped, say so and mark legibility as
"partial" or "unclear" instead of guessing labels."""


class ScreenshotReading(BaseModel):
    description: str = Field(description="2-4 sentences: what the screen is and what it shows")
    ui_labels: list[str] = Field(description="Exact visible labels of menus, tabs, fields, buttons, settings")
    legibility: Literal["clear", "partial", "unclear"]


def as_text(reading: ScreenshotReading) -> str:
    labels = ", ".join(reading.ui_labels[:25])
    return f"{reading.description} Visible labels: {labels}." if labels else reading.description


async def describe_image(
    fetcher: PoliteFetcher, url: str, title: str, context: str, usage: Usage
) -> ScreenshotReading | None:
    """Returns None when the image can't be used (too small, too big, wrong type, download failed)."""
    resp = await fetcher.get(url)
    media_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type == "image/jpg":
        media_type = "image/jpeg"
    data = resp.content
    if media_type not in MEDIA_TYPES or not (MIN_BYTES <= len(data) <= MAX_BYTES):
        return None

    response = await client().messages.parse(
        model=settings.vision_model,
        max_tokens=2048,
        output_config={"effort": "low"},
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                             "data": base64.standard_b64encode(data).decode()}},
                {"type": "text", "text": PROMPT.format(title=title, context=context[:700])},
            ],
        }],
        output_format=ScreenshotReading,
    )
    usage.add(response)
    return response.parsed_output
