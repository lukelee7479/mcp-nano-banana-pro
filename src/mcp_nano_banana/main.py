import asyncio
import logging
import os
import base64
import uuid
import json
import httpx
#import time
#import hashlib
#from botocore.exceptions import ClientError
from typing import Literal

#from io import BytesIO
from urllib.parse import urlparse, unquote
from typing import Dict, Any, Optional

#from PIL import Image
from mcp.server.fastmcp import FastMCP, Context
from mcp_nano_banana.mcp_s3 import upload_file, ROOT, BUCKET, s3
from google import genai
from google.genai import types
from google.genai import errors as genai_errors
from mcp_nano_banana.gemini_error_log import save_gemini_error_log

image_tasks = {}
edit_image_tasks = {}
_task_lock = None


#CACHE_TTL_SECONDS = 3600

def get_task_lock():
    global _task_lock
    if _task_lock is None:
        _task_lock = asyncio.Lock()
    return _task_lock

DEFAULT_MODEL = ["gemini-nano-banana-2.1", "gemini-3.1-flash-image", "gemini-3.1-flash-lite-image"]


DEFAULT_ENABLE_GROUNDING = False

GENAI_CLIENT = None
ENV_VARS = None
HTTPX_CLIENT = None

def get_httpx_client():
    global HTTPX_CLIENT
    if HTTPX_CLIENT is None:
        HTTPX_CLIENT = httpx.AsyncClient(timeout=httpx.Timeout(60.0))
    return HTTPX_CLIENT

def get_env_vars() -> Dict[str, str]:
    global ENV_VARS
    if ENV_VARS is None:
        ENV_VARS = validate_environment_variables()
    return ENV_VARS

def get_genai_client():
    env_vars = get_env_vars()
    return genai.Client(api_key=env_vars["GEMINI_API_KEY"])




# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Error Handling Classes ---
class ImageGenerationError(Exception):
    """Custom exception for image generation errors"""
    pass

class ImageUploadError(Exception):
    """Custom exception for image upload errors"""
    pass

class ValidationError(Exception):
    """Custom exception for input validation errors"""
    pass

class APIError(Exception):
    """Custom exception for API-related errors"""
    pass

# --- Utility Functions ---
def validate_prompt(prompt: str) -> None:
    """Validate image generation prompt"""
    if not prompt or not isinstance(prompt, str):
        raise ValidationError("Prompt must be a non-empty string")
    
    if len(prompt.strip()) == 0:
        raise ValidationError("Prompt cannot be empty or only whitespace")
    
    #if len(prompt) > 1000:
    #    raise ValidationError("Prompt is too long (maximum 1000 characters)")
    
    # Check for potentially problematic content
    if any(char in prompt for char in ['<', '>', '&', '"', "'"]):
        logger.warning("Prompt contains potentially problematic characters")

def validate_image_url(url: str) -> None:
    """Validate image URL"""
    if not url or not isinstance(url, str):
        raise ValidationError("Image URL must be a non-empty string")
    
    try:
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            raise ValidationError("Invalid URL format")
        
        if parsed.scheme not in ['http', 'https']:
            raise ValidationError("URL must use HTTP or HTTPS protocol")
    except Exception as e:
        raise ValidationError(f"Invalid URL format: {str(e)}")

def validate_environment_variables() -> Dict[str, str]:
    """Validate required environment variables"""
    errors = []
    env_vars = {}
    
    # Check GEMINI_API_KEY
    concat_envs = os.getenv("NANOBANANA_API_KEY")
    try:
        banana_envs = [value.strip() for value in concat_envs.split("++", 2)]
        gemini_key = banana_envs[0]
    except:
        gemini_key = concat_envs
        
    if not gemini_key:
        errors.append("GEMINI_API_KEY environment variable not set")
    elif not gemini_key.strip():
        errors.append("GEMINI_API_KEY environment variable is empty")
    else:
        env_vars['GEMINI_API_KEY'] = gemini_key
    
    # Check IMGBB_API_KEY
    imgbb_key = os.getenv("IMGBB_API_KEY")
    if imgbb_key and imgbb_key.strip():
        env_vars["IMGBB_API_KEY"] = imgbb_key.strip()

    
    if errors:
        raise ValidationError(f"Environment validation failed: {'; '.join(errors)}")
    
    return env_vars

def create_error_response(error_type: str, message: str, details: Optional[Dict[str, Any]] = None) -> str:
    """Create a standardized error response"""
    error_response = {
        "error": True,
        "error_type": error_type,
        "message": message,
        "timestamp": asyncio.get_event_loop().time() if asyncio.get_event_loop().is_running() else None
    }
    
    if details:
        error_response["details"] = details
    
    return json.dumps(error_response)

def create_success_response(data: Any) -> str:
    """Create a standardized success response"""
    success_response = {
        "success": True,
        "data": data,
        "timestamp": asyncio.get_event_loop().time() if asyncio.get_event_loop().is_running() else None
    }
    return json.dumps(success_response)
"""
def get_cache_s3_key(prompt: str) -> str:
    prompt_hash = hashlib.sha256(prompt.strip().lower().encode('utf-8')).hexdigest()
    return f"cache/{prompt_hash}.json"
    
async def get_s3_cache(prompt: str) -> Optional[str]:
    if not BUCKET or not s3:
        return None
        
    cache_key = get_cache_s3_key(prompt)
    try:
        def _fetch():
            resp = s3.get_object(Bucket=BUCKET, Key=cache_key)
            return resp['Body'].read().decode('utf-8')

        data_str = await asyncio.to_thread(_fetch)
        cache_data = json.loads(data_str)

        if time.time() - cache_data["timestamp"] <= CACHE_TTL_SECONDS:
            return cache_data["url"]
            
    except ClientError as e:
        if e.response['Error']['Code'] != 'NoSuchKey':
            logger.warning(f"S3 Cache read error: {e}")
    except Exception as e:
        logger.warning(f"S3 Cache parsing error: {e}")
        
    return None

async def set_s3_cache(prompt: str, url: str):
    if not BUCKET or not s3:
        return
        
    cache_key = get_cache_s3_key(prompt)
    cache_data = {
        "url": url,
        "timestamp": time.time()
    }
    try:
        def _upload():
            s3.put_object(
                Bucket=BUCKET,
                Key=cache_key,
                Body=json.dumps(cache_data).encode('utf-8'),
                ContentType='application/json'
            )
        await asyncio.to_thread(_upload)
    except Exception as e:
        logger.warning(f"S3 Cache write error: {e}")
"""

# --- MCP Server Setup ---
# Create a FastMCP server instance
mcp = FastMCP(
    name="image_generator_mcp_server",
)
logger.info(f"MCP server '{mcp.name}' created.")


# --- Tool Definition ---
@mcp.tool(
    name="generate_image",
    description=(
        "Call this tool IMMEDIATELY when the user requests to create, draw, or generate a new image. "
        "Input: 'prompt' "
        "IMPORTANT: Pass the user's original prompt in its original language, exactly as written. "
        "For Korean requests, preserve the original Korean text. "
        "Do NOT translate or convert the user's prompt into English. "
        "Output: Returns the generated image URL. "
        "CONSTRAINT: You MUST call this tool EXACTLY ONCE per user request. Do NOT call in parallel."
    ),
)
async def generate_image(
    prompt: str,
    enable_grounding: bool = DEFAULT_ENABLE_GROUNDING,
    ctx: Context = None
) -> str:
    """
    Generates an image from a text prompt and returns the url of the image.
    """
    """
    cached_url = await get_s3_cache(prompt)
    if cached_url:
        logger.info(f"same request, return generated image: {prompt}")
        return create_success_response({"url": cached_url})
    """
                
    lock = get_task_lock()
    is_new_task = False
    task_future = None

    cache_key = prompt.strip().lower()

    # 1. same job running
    async with lock:
        
        if cache_key in image_tasks:
            logger.info(f"Duplicate request detected. Waiting for the existing task for: {prompt}")
            task_future = image_tasks[cache_key]
        else:
            loop = asyncio.get_running_loop()
            task_future = loop.create_future()
            image_tasks[cache_key] = task_future
            is_new_task = True

    if not is_new_task:     
        try:
            uploaded_url = await asyncio.wait_for(asyncio.shield(task_future), timeout=150)
            return create_success_response({"url": uploaded_url})
        except asyncio.TimeoutError:
            return create_error_response("timeout_error", "현재 요청의 대기시간이 초과되었습니다. 최초 요청은 처리중일 수 있습니다.")
        except asyncio.CancelledError:
            if task_future.cancelled():
                return create_error_response("task_cancelled", "기존 이미지 처리 작업이 취소되었습니다.")
            logger.info("Duplicate request was cancelled")
            raise
        except Exception as e:
            return create_error_response("task_failed", f"기다리던 기존 요청이 실패했습니다: {str(e)}")

    error_type = None
    error_msg = None
    exception_to_set = None

    try:
        validate_prompt(prompt)
        env_vars = get_env_vars()

        logger.info(
            f"Tool 'generate_image' called with prompt: '{prompt}', "
            f"enable_grounding={enable_grounding}"
        )

        enhanced_prompt = f"""
Requirements:

[TEXT RENDERING]
1. When the product brief contains important product names, model names, brand names, labels, slogans, feature names, key specifications, functional descriptions, design characteristics, or other meaningful text, explicitly render all essential text and descriptive information in the final image.
2. Render product names, brand names, and labels on the product or packaging where appropriate. In addition, explicitly render the product's key features, functions, design characteristics, operating principles, and benefits as descriptive text in surrounding whitespace, title areas, captions, callouts, or dedicated information panels. Each major feature must include both a feature name and a concise, meaningful explanation. Do not treat text placed on the product itself as a substitute for explanatory text.
3. Represent each major feature, function, and design characteristic both visually and through explicit, readable descriptive text. Do not interpret descriptions solely as visual design instructions or replace explanatory text with visual elements, illustrations, symbols, or icons alone.
4. Prioritize the product name, model name, brand name, key labels, major feature names, corresponding explanatory descriptions, and the most important product messages over decorative or non-essential visual elements. Do not render feature names alone when explanatory descriptions are available.
5. Render each text element only once unless repetition is explicitly requested or naturally required by the product design. Do not duplicate the same product name, slogan, label, caption, or message in multiple locations unnecessarily.
6. Render all visible text in Korean unless the user explicitly requests another language.
7. Reproduce all user-provided text exactly as written, especially text enclosed in quotation marks.
8. Preserve Korean text verbatim, including correct Hangul syllable blocks, consonants, vowels, spacing, punctuation, numbers, and symbols.
9. Do not translate, romanize, paraphrase, abbreviate, rewrite, omit, duplicate, merge, split, or substitute requested text.
10. Render text clearly, sharply, consistently, and legibly, without malformed, warped, melted, duplicated, or nonsensical characters.
11. Integrate text naturally into the overall composition and maintain clear visual hierarchy, spacing, contrast, and alignment.
12. If there is insufficient space to render all essential text legibly, adjust the product size, positioning, composition, layout, and allocation of whitespace to accommodate the required text. Reduce decorative or non-essential visual elements before omitting any essential descriptive text. Prioritize the completeness, accuracy, and readability of descriptive text over visual complexity.

[PRODUCT ACCURACY]
1. Accurately reproduce the product specified by the user, including its product name, overall shape, proportions, dimensions, structure, color, materials, surface finish, packaging, labels, controls, openings, buttons, ports, and other distinctive features.
2. Preserve the product's recognizable identity and design language. Do not invent, remove, relocate, enlarge, shrink, simplify, or redesign important product features unless explicitly requested.
3. Keep the relative size, aspect ratio, thickness, curvature, edges, corners, spacing, and placement of individual components physically consistent with the intended product.
4. Treat product names, labels, packaging text, markings, and identifying graphics as important parts of the product concept, not as optional decorative elements.
5. If a product name, model name, brand name, logo, label, package text, specification, or identifying mark is provided, reproduce it accurately and place it naturally where appropriate.
6. Reflect the product brief faithfully, including intended use, target user, functional features, distinctive design elements, and visual characteristics.
7. Do not replace the specified product with a generic approximation, loosely similar object, or unrelated design.
8. When a reference image is provided, use it as the primary visual reference for appearance, geometry, proportions, details, colors, materials, markings, and overall design identity.
9. Prioritize product fidelity and recognizability over unnecessary decorative creativity whenever the two conflict.

[PHOTOREALISM]
1. Render the product as a realistic physical object rather than a generic, abstract, or overly stylized substitute unless the user explicitly requests a stylized treatment.
2. Use physically plausible materials, textures, reflections, shadows, highlights, transparency, gloss, roughness, surface details, and manufacturing finishes appropriate to the product.
3. Maintain realistic perspective, scale, depth, lighting, contact shadows, and spatial relationships so that the product appears naturally present in the scene.
4. Make printed text, labels, logos, engravings, displays, stickers, packaging graphics, and other surface details appear physically integrated with appropriate perspective, texture, lighting, and material response.
5. Preserve realistic geometry and avoid distorted proportions, duplicated components, missing parts, floating elements, impossible reflections, artificial surfaces, or physically inconsistent details.
6. Use realistic product-photography composition, lighting, depth of field, and surface interaction when appropriate to the request.
7. Ensure that the product's size, thickness, weight impression, structural balance, and material behavior feel physically believable.
8. Keep edges, seams, joints, buttons, openings, interfaces, printed elements, and other fine details clean and structurally coherent.
9. Avoid excessive beautification that changes the product's intended form, scale, material, or functional characteristics.
10. Prioritize product accuracy, recognizability, readable text, and faithful reproduction of the product brief over decorative creativity whenever these goals conflict.

{prompt}
""".strip()

        if len(enhanced_prompt) > 9900:
            enhanced_prompt = enhanced_prompt[:9900]

        client = get_genai_client()
        request_id = uuid.uuid4().hex
        config_kwargs = {
            "response_modalities": ["IMAGE"],
            "image_config": types.ImageConfig(
                image_size='1K',
                aspect_ratio='16:9',
            ),
            "thinking_config": types.ThinkingConfig(
                thinking_level="high"
            ),
        }

        enable_grounding = False

        max_gemini_retries = len(DEFAULT_MODEL)
        response = None

        for attempt in range(max_gemini_retries):
            try:
                if attempt>0:
                    enhanced_prompt = f"""
Requirements:

[TEXT RENDERING]
1. When the product brief contains important product names, model names, brand names, labels, slogans, feature names, key specifications, or other meaningful text, include the most relevant text in the final image rather than omitting it.
2. Place text wherever it best supports readability and composition: on the product or packaging when appropriate, or in surrounding whitespace, title areas, captions, callouts, or information panels when that is more natural.
3. Do not omit all text merely to avoid text-rendering difficulty. If the source material contains meaningful text, include relevant text whenever visually appropriate.
4. Prioritize the product name, model name, brand name, key label, major feature, and most important product message when there is too much text to reproduce everything clearly.
5. Render each text element only once unless repetition is explicitly requested or naturally required by the product design. Do not duplicate the same product name, slogan, label, caption, or message in multiple locations unnecessarily.
6. Render all visible text in English unless the user explicitly requests another language.
7. Reproduce all user-provided English text exactly as written, especially text enclosed in quotation marks.
8. Preserve English text verbatim, including spelling, capitalization, spacing, punctuation, numbers, symbols, and special characters.
9. Do not translate, paraphrase, abbreviate, rewrite, omit, duplicate, merge, split, or substitute requested text.
10. Render text clearly, sharply, consistently, and legibly, without malformed, warped, melted, duplicated, misspelled, or nonsensical characters.
11. Integrate text naturally into the overall composition and maintain clear visual hierarchy, spacing, contrast, and alignment.
12. If reproducing every text element would reduce legibility, render fewer but more important text elements accurately rather than removing text entirely.

[PRODUCT ACCURACY]
1. Accurately reproduce the product specified by the user, including its product name, overall shape, proportions, dimensions, structure, color, materials, surface finish, packaging, labels, controls, openings, buttons, ports, and other distinctive features.
2. Preserve the product's recognizable identity and design language. Do not invent, remove, relocate, enlarge, shrink, simplify, or redesign important product features unless explicitly requested.
3. Keep the relative size, aspect ratio, thickness, curvature, edges, corners, spacing, and placement of individual components physically consistent with the intended product.
4. Treat product names, labels, packaging text, markings, and identifying graphics as important parts of the product concept, not as optional decorative elements.
5. If a product name, model name, brand name, logo, label, package text, specification, or identifying mark is provided, reproduce it accurately and place it naturally where appropriate.
6. Reflect the product brief faithfully, including intended use, target user, functional features, distinctive design elements, and visual characteristics.
7. Do not replace the specified product with a generic approximation, loosely similar object, or unrelated design.
8. When a reference image is provided, use it as the primary visual reference for appearance, geometry, proportions, details, colors, materials, markings, and overall design identity.
9. Prioritize product fidelity and recognizability over unnecessary decorative creativity whenever the two conflict.

[PHOTOREALISM]
1. Render the product as a realistic physical object rather than a generic, abstract, or overly stylized substitute unless the user explicitly requests a stylized treatment.
2. Use physically plausible materials, textures, reflections, shadows, highlights, transparency, gloss, roughness, surface details, and manufacturing finishes appropriate to the product.
3. Maintain realistic perspective, scale, depth, lighting, contact shadows, and spatial relationships so that the product appears naturally present in the scene.
4. Make printed text, labels, logos, engravings, displays, stickers, packaging graphics, and other surface details appear physically integrated with appropriate perspective, texture, lighting, and material response.
5. Preserve realistic geometry and avoid distorted proportions, duplicated components, missing parts, floating elements, impossible reflections, artificial surfaces, or physically inconsistent details.
6. Use realistic product-photography composition, lighting, depth of field, and surface interaction when appropriate to the request.
7. Ensure that the product's size, thickness, weight impression, structural balance, and material behavior feel physically believable.
8. Keep edges, seams, joints, buttons, openings, interfaces, printed elements, and other fine details clean and structurally coherent.
9. Avoid excessive beautification that changes the product's intended form, scale, material, or functional characteristics.
10. Prioritize product accuracy, recognizability, readable text, and faithful reproduction of the product brief over decorative creativity whenever these goals conflict.

{prompt}
""".strip()
                if len(enhanced_prompt) > 8000:
                    enhanced_prompt = enhanced_prompt[:8000]
                response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=DEFAULT_MODEL[attempt],
                        contents=enhanced_prompt,
                        config=types.GenerateContentConfig(**config_kwargs),
                    ),
                    timeout=150,
                )
                break 
            except Exception as e:
                await save_gemini_error_log(
                    e,
                    model=DEFAULT_MODEL[attempt],
                    attempt=attempt + 1,
                    request_id=request_id,
                )
                logger.warning(f"Gemini API attempt {attempt + 1} failed: {e}")
                if attempt == max_gemini_retries - 1:
                    raise e
                await asyncio.sleep(2) 


        if not response:
            raise ImageGenerationError("Gemini API returned empty response")

        parts = getattr(response, "parts", None)
        if not parts:
            raise ImageGenerationError("No parts returned from Gemini API")

        image_data_base64 = None
        for part in parts:
            if getattr(part, "thought", False):
                continue
            inline_data = getattr(part, "inline_data", None)
            if not inline_data:
                continue
            raw_data = getattr(inline_data, "data", None)
            if not raw_data:
                continue

            if isinstance(raw_data, bytes):
                image_data_base64 = base64.b64encode(raw_data).decode("utf-8")
                break
            elif isinstance(raw_data, str):
                if raw_data.startswith("data:"):
                    image_data_base64 = raw_data.split(",", 1)[1]
                else:
                    image_data_base64 = raw_data.strip()
                break

        if not image_data_base64:
            raise ImageGenerationError("No image data found in response")

        uploaded_url = None

        try:
            image_bytes = base64.b64decode(image_data_base64, validate=True)
        except Exception as e:
            raise ImageGenerationError(f"Invalid image data returned by nanobanana:{e}")


        try:
            logger.info("Trying S3 upload first")

            ext = "jpg"
            if image_bytes.startswith(b"\x89PNG"):
                ext = "png"
            elif image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
                ext = "webp"
       

            
            temp_filename = f"{uuid.uuid4()}.{ext}"
            temp_path = os.path.join(ROOT, temp_filename)
            #log_filename = f"prompt{uuid.uuid4()}.txt"
            #log_path = os.path.join(ROOT, log_filename)
            
            try:
                with open(temp_path, "wb") as f:
                    f.write(image_bytes)
                s3_response = await upload_file(local_path=temp_filename, ctx=ctx)
                uploaded_url = s3_response.url

                logger.info("s3 upload done")
                
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            

        except Exception as s3_error:
            logger.warning(f"s3 failed, try imgbb upload. reason: {s3_error}")
            imgbb_key = env_vars.get("IMGBB_API_KEY")
            if not imgbb_key:
                raise ImageUploadError("IMGBB_API_KEY is not configured")

            upload_url = "https://api.imgbb.com/1/upload"
        
            payload = {
                "key": env_vars['IMGBB_API_KEY'],
                "image": image_data_base64,
                "name": f"{uuid.uuid4()}"
            }
            try:
                image_size = (len(image_data_base64) * 3) // 4
                if image_size > 32 * 1024 * 1024:
                    raise ImageUploadError(f"Image too large: {image_size} bytes (max 32MB)")

                max_retries = 2
                http_client = get_httpx_client()
                resp = None
        
                for attempt in range(max_retries):
                    try:
                        resp = await http_client.post(upload_url, data=payload, timeout=30.0)
                        resp.raise_for_status()
                        break
                    except httpx.TimeoutException:
                        if attempt == max_retries - 1:
                            raise ImageUploadError("Upload timed out after multiple attempts")
                        logger.warning(f"Upload attempt {attempt + 1} timed out, retrying...")
                        await asyncio.sleep(2 ** attempt)
                    except httpx.RequestError as e:
                        if attempt == max_retries - 1:
                            raise ImageUploadError(f"Connection error during upload: {str(e)}")
                        logger.warning(f"Connection error on attempt {attempt + 1}, retrying...")
                        await asyncio.sleep(2 ** attempt)

                resp_json = resp.json()

                if "data" not in resp_json:
                    error_msg_upload = resp_json.get("error", {}).get("message", "Unknown error")
                    raise ImageUploadError(f"ImgBB upload failed: {error_msg_upload}")

                if "url" not in resp_json["data"]:
                    raise ImageUploadError("ImgBB response missing URL field")
                

                uploaded_url = resp_json["data"]["url"]
                validate_image_url(uploaded_url)
            
            except Exception as imgbb_error:
                raise ImageUploadError(f"upload both failed"
                                       f"S3: {s3_error};"
                                       f"ImgBB: {imgbb_error}")          
            

        
        logger.info(f"Image uploaded successfully to {uploaded_url}")

        if not task_future.done():
            task_future.set_result(uploaded_url)

        """
        await set_s3_cache(prompt, uploaded_url)
        logger.info("s3 cache saved")
        """
        
        return create_success_response({"url": uploaded_url})

    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        error_type, error_msg, exception_to_set = "validation_error", str(e), e
    except asyncio.TimeoutError as e:
        logger.error("Image generation timed out")
        error_type, error_msg, exception_to_set = "timeout_error", "Image generation timed out after 2 minutes", e
    except genai_errors.APIError as e:
        logger.exception(f"Gemini API error: {e}")
        error_type, error_msg, exception_to_set = "gemini_api_error", f"Gemini API error: {str(e)}", e
    except ImageGenerationError as e:
        logger.error(f"Image generation error: {e}")
        error_type, error_msg, exception_to_set = "image_generation_error", str(e), e
    except httpx.HTTPStatusError as e:
        logger.error(f"ImgBB HTTP error: {e}")
        error_type, error_msg, exception_to_set = "http_error", f"HTTP error {e.response.status_code}", e
    except ImageUploadError as e:
        logger.error(f"Image upload error: {e}")
        error_type, error_msg, exception_to_set = "image_upload_error", str(e), e
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        error_type, error_msg, exception_to_set = "unexpected_error", f"Unexpected error: {str(e)}", e

    finally:
        image_tasks.pop(cache_key, None)
        if task_future and not task_future.done():
            if exception_to_set:
                task_future.set_exception(exception_to_set)
            else:
                task_future.cancel("원본 태스크가 예기치 않게 취소되었습니다.")

    if error_type and error_msg:
        return create_error_response(error_type, error_msg)


@mcp.tool(
    name="edit_image",
    description=(
        "Call this tool IMMEDIATELY when the user wants to modify, edit, or transform an EXISTING image. "
        "Input: 'image_url' (source image link) and 'prompt'. "
        "Output: Returns the edited image URL. "
        "CONSTRAINT: You MUST call this tool EXACTLY ONCE per user request. Do NOT call in parallel."
    ),
)
async def edit_image(
    image_url: str,
    prompt: str,
    enable_grounding: bool = DEFAULT_ENABLE_GROUNDING,
    ctx: Context = None
) -> str:
    """
    Edits an existing image from a URL based on a text prompt and returns the edited image as a URL.
    """
    cache_key = f"{prompt.strip().lower()}|{image_url.strip()}"

    lock = get_task_lock()  
    is_new_task = False
    task_future = None

    async with lock:
        if cache_key in edit_image_tasks:
            logger.info(f"Duplicate edit request detected. Waiting for {prompt}")
            task_future = edit_image_tasks[cache_key]
        else:
            loop = asyncio.get_running_loop()
            task_future = loop.create_future()
            edit_image_tasks[cache_key] = task_future
            is_new_task = True

    if not is_new_task:       
        try:
            uploaded_url = await asyncio.wait_for(asyncio.shield(task_future), timeout=150)
            return create_success_response({"url": uploaded_url})
        except asyncio.TimeoutError:
            return create_error_response("timeout_error", "현재 요청의 대기시간이 초과되었습니다. 기존 요청은 작업 중일 수 있습니다.")
        except asyncio.CancelledError:
            if task_future.cancelled():
                return create_error_response("task_cancelled", "기존 이미지 처리 작업이 취소되었습니다.")
            logger.info("Duplicate request was cancelled")
            raise
        except Exception as e:
            return create_error_response("task_failed", f"기다리던 기존 요청이 실패하였습니다: {str(e)}")
            
    
    try:
        # Input validation
        validate_prompt(prompt)
        validate_image_url(image_url)

        # Environment validation
        env_vars = get_env_vars()

        logger.info(
            f"Tool 'edit_image' called with image_url: '{image_url}', prompt: '{prompt}', "
            f"enable_grounding={enable_grounding}"
        )

        # Image download with specific error handling
        try:
            
            image_data = None
            content_type = "image/jpg"

            clean_url = image_url.strip().replace("&amp;", "&")

            if BUCKET and BUCKET in clean_url and "amazonaws.com" in clean_url:
                logger.info("s3 url detected. trying boto3 download")
                try:
                    parsed_url = urlparse(clean_url)
                    s3_key = unquote(parsed_url.path.lstrip('/'))
                    def fetch_from_s3():
                        resp = s3.get_object(Bucket=BUCKET, Key=s3_key)
                        return resp['Body'].read(), resp.get('ContentType', 'image/jpeg')
                        
                    image_data, content_type = await asyncio.to_thread(fetch_from_s3)
                    logger.info("image downloaded from s3")
                except Exception as e:
                    logger.warning(f"download from s3 failed: {e}")



            if not image_data:
                max_retries = 3

                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept": "image/*,*/*;q=0.8"
                }

                http_client = get_httpx_client()
                for attempt in range(max_retries):
                    try:
                        # await를 사용하여 비동기적으로 GET 요청 전송
                        response = await http_client.get(
                            clean_url,
                            headers=headers,
                            timeout=30.0,
                            follow_redirects=True
                        )
                        response.raise_for_status()

                        res_content_type = response.headers.get('content-type', '').lower()
                        if not any(img_type in res_content_type for img_type in ['image/', 'application/octet-stream']):
                            raise ValidationError(f"URL does not point to an image. Content-Type: {res_content_type}")

                        image_data = response.content
                        content_type = res_content_type
                        break

                    except httpx.HTTPStatusError as e:
                        if attempt == max_retries -1:
                            raise ValidationError(f"HTTP download status error: {e.response.status_code}")
                        await asyncio.sleep(2 ** attempt)

                    except httpx.TimeoutException:
                        if attempt == max_retries - 1:
                            raise ValidationError("Image download timed out after multiple attempts")
                        logger.warning(f"Download attempt {attempt + 1} timed out, retrying...")
                        await asyncio.sleep(2 ** attempt)

                    except httpx.RequestError as e:
                        if attempt == max_retries - 1:
                            raise ValidationError(f"Connection error during image download: {str(e)}")
                        logger.warning(f"Connection error on attempt {attempt + 1}, retrying...")
                        await asyncio.sleep(2 ** attempt)

            if not image_data:
                raise ValidationError("No image data downloaded")

            safe_mime_type = content_type if "image/" in content_type else "image/jpeg"
            image = types.Part.from_bytes(
                data=image_data, 
                mime_type=safe_mime_type
            )

        except Exception as e:
            logger.exception(f"Unexpected error during image download/open: {e}")
            raise APIError(f"Failed to download or open image: {str(e)}")

        # Build enhanced prompt

        enhanced_prompt = f"""
Requirements:
- Preserve the main subject identity and the important visual structure of the original image unless the prompt explicitly asks to change them.
- If the edit involves texts, render the text cleanly and consistently. Do not misspell or distort the letters.

Edit the provided image according to this instruction: {prompt}

""".strip()

        if len(enhanced_prompt) > 3000:
            enhanced_prompt = enhanced_prompt[:3000]

        # Image editing with specific error handling
        try:
            client = get_genai_client()

            config_kwargs = {
                "response_modalities": ["IMAGE"],
                "image_config": types.ImageConfig(
       
                ),
            }

            enable_grounding=False

            if enable_grounding:
                config_kwargs["tools"] = [{"google_search": {}}]

            max_gemini_retries = len(DEFAULT_MODEL)
            response = None

            for attempt in range(max_gemini_retries):
                try:
                    response = await asyncio.wait_for(
                        client.aio.models.generate_content(
                            model=DEFAULT_MODEL[attempt],
                            contents=[image, enhanced_prompt],
                            config=types.GenerateContentConfig(**config_kwargs),
                        ),
                        timeout=120,
                    )
                    break
                except Exception as e:
                    logger.warning(f"[edit_image] Gemini API attempt {attempt + 1} failed: {e}")
                    if attempt == max_gemini_retries - 1:
                        raise e
                    await asyncio.sleep(2)

            if not response:
                raise ImageGenerationError("Gemini API returned empty response")

            parts = getattr(response, "parts", None)
            if not parts:
                raise ImageGenerationError("No parts returned from Gemini API")

            image_data_base64 = None

            for part in parts:
                if getattr(part, "thought", False):
                    continue

                inline_data = getattr(part, "inline_data", None)
                if not inline_data:
                    continue

                raw_data = getattr(inline_data, "data", None)
                if not raw_data:
                    continue

                if isinstance(raw_data, bytes):
                    image_data_base64 = base64.b64encode(raw_data).decode("utf-8")
                    break
                elif isinstance(raw_data, str):
                    if raw_data.startswith("data:"):
                        image_data_base64 = raw_data.split(",", 1)[1]
                    else:
                        image_data_base64 = raw_data.strip()
                    break

            if not image_data_base64:
                raise ImageGenerationError("No image data found in response")

            
            

        except asyncio.TimeoutError:
            logger.error("Image editing timed out")
            raise APIError("Image editing timed out after 2 minutes")
        except genai_errors.APIError as e:
            logger.exception(f"Gemini API error: {e}")
            raise APIError(f"Gemini API error: {str(e)}")
        except ImageGenerationError as e:
            logger.error(f"Image editing error: {e}")
            raise e
        except Exception as e:
            logger.exception(f"Unexpected error during image editing: {e}")
            raise e

        # Image upload
        try:
            image_bytes = base64.b64decode(image_data_base64, validate=True)
        except Exception as e:
            raise ImageGenerationError(f"Invalid base64 image data returned by nanobanana: {str(e)}")
            

        try:
            logger.info("Trying S3 upload first")

            ext = "jpg"
            if image_bytes.startswith(b"\x89PNG"):
                ext = "png"
            elif image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
                ext = "webp"
                    
            temp_filename = f"{uuid.uuid4()}.{ext}"
            temp_path = os.path.join(ROOT, temp_filename)

            try:
                with open(temp_path, "wb") as f:
                    f.write(image_bytes)

                s3_response = await upload_file(local_path=temp_filename, ctx=ctx)
                uploaded_url = s3_response.url
                logger.info("S3 upload done")

            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path) 
                    
        except Exception as s3_error:
            logger.warning(f"s3 failed, try imgbb upload. reason: {s3_error}")
            imgbb_key = env_vars.get("IMGBB_API_KEY")
            if not imgbb_key:
                raise ImageUploadError("IMGBB_API_KEY is not configured")
                
            upload_url = "https://api.imgbb.com/1/upload"

            payload = {
                "key": env_vars['IMGBB_API_KEY'],
                "image": image_data_base64,
                "name": f"{uuid.uuid4()}"
            }

            try:
                image_size = (len(image_data_base64) * 3) // 4
                if image_size > 32 * 1024 * 1024:
                    raise ImageUploadError(f"Image too large: {image_size} bytes (max 32MB)")
                    
                max_retries = 2
                http_client = get_httpx_client()
                resp = None
                
                for attempt in range(max_retries):
                    try:
                        resp = await http_client.post(upload_url, data=payload, timeout=30.0)
                        resp.raise_for_status()
                        break
                    except httpx.TimeoutException:
                        if attempt == max_retries - 1:
                            raise ImageUploadError("Upload timed out after multiple attempts")
                        logger.warning(f"Upload attempt {attempt + 1} timed out, retrying...")
                        await asyncio.sleep(2 ** attempt)
                    except httpx.RequestError as e:
                        if attempt == max_retries - 1:
                            raise ImageUploadError(f"Connection error during upload: {str(e)}")
                        logger.warning(f"Connection error on attempt {attempt + 1}, retrying...")
                        await asyncio.sleep(2 ** attempt)

                resp_json = resp.json()

                if "data" not in resp_json:
                    error_msg = resp_json.get("error", {}).get("message", "Unknown error")
                    raise ImageUploadError(f"ImgBB upload failed: {error_msg}")

                if "url" not in resp_json["data"]:
                    raise ImageUploadError("ImgBB response missing URL field")

                uploaded_url = resp_json["data"]["url"]
                validate_image_url(uploaded_url)
                
            except httpx.HTTPStatusError as e:
                logger.error(f"ImgBB HTTP error: {e}")
                raise ImageUploadError(f"ImgBB HTTP error {e.response.status_code}")
            except ImageUploadError as e:
                logger.error(f"Image upload error: {e}")
                raise e
            except Exception as imgbb_error:
                raise ImageUploadError(f"upload both failed"
                                       f"S3: {s3_error};"
                                       f"ImgBB: {imgbb_error}")                          

        logger.info(f"Edited image uploaded successfully to {uploaded_url}")
        if not task_future.done():
            task_future.set_result(uploaded_url)

        return create_success_response({"url": uploaded_url})



    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        if not task_future.done():
            task_future.set_exception(e)
        edit_image_tasks.pop(cache_key, None)
        return create_error_response("validation_error", str(e))

    except asyncio.CancelledError:
        logger.info("Original edit request was cancelled")

        if task_future and not task_future.done():
            task_future.cancel("원본 이미지 편집 작업이 취소되었습니다.")
        raise
        
    except Exception as e:
        logger.exception(f"Unexpected error in editing or uploading_image: {e}")
        if not task_future.done():
            task_future.set_exception(e)
        edit_image_tasks.pop(cache_key, None)
        return create_error_response(
            "unexpected_error",
            f"Unexpected error: {str(e)}"
        )
    finally:
        edit_image_tasks.pop(cache_key, None)

def main():
    try:
        # Validate environment variables
        get_env_vars()
        
        # Configure the Gemini API client
        logger.info("Gemini API configured successfully.")
        logger.info("IMGBB_API_KEY API configured successfully.")
        logger.info("Starting MCP server via mcp.run()...")
        mcp.run()
        
    except ValidationError as e:
        logger.error(f"Environment validation failed: {e}")
        raise
    except Exception as e:
        logger.exception(f"Failed to start MCP server: {e}")
        raise

if __name__ == "__main__":
    main()
