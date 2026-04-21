import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

import os
import streamlit as st
from google import genai
from dotenv import load_dotenv
from vector_store import create_vector_store
from PIL import Image
from io import BytesIO
from huggingface_hub import InferenceClient


# Load env variables
load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

db = create_vector_store()

if "history" not in st.session_state:
    st.session_state.history = []

MAX_HISTORY = 10

# ---------------- FUNCTIONS ---------------- #

def generate_content(prompt, topic):
    docs = db.similarity_search(topic, k=3)

    if docs:
        context = "\n\n".join([doc.page_content for doc in docs])
    else:
        context = "No examples available."

    final_prompt = f"""
You are a world-class marketing copywriter.

REFERENCE EXAMPLES (for tone/style understanding only):
{context}

STRICT INSTRUCTIONS:
- DO NOT copy any content from examples
- Generate ORIGINAL content only
- Content MUST be highly relevant to the given topic
- Adapt writing style strictly based on the tone
- Output must look like real-world marketing content

INPUT DETAILS:
{prompt}

CONTENT REQUIREMENTS:
- Fully aligned with the topic
- Clear, specific, and not generic
- Emotionally engaging and persuasive
- Use real-world marketing language (not robotic)

STRUCTURE RULES:
- Ad Copy → Headline + Body + CTA
- Email → Subject + Body + CTA
- Social → Caption + Hashtags

TONE HANDLING:
- Professional → Formal, clean, business-like
- Casual → Friendly, conversational
- Persuasive → Strong, emotional, action-driven

IMPORTANT:
- Avoid vague phrases
- Avoid generic filler text
- Make it feel like it was written for THIS exact topic

Generate high-quality marketing content now.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=final_prompt
    )

    return response.text

def generate_ad(topic, tone):
    prompt = f"""
    You are a professional marketing expert.

    Generate a high-converting advertisement copy.

    Topic: {topic}
    Tone: {tone}

    Include:
    - Headline
    - Body
    - Call to Action
    """
    return generate_content(prompt, topic)


def generate_email(topic, tone):
    prompt = f"""
    You are an expert email marketer.

    Generate a marketing email.

    Topic: {topic}
    Tone: {tone}

    Include:
    - Subject
    - Body
    - CTA
    """
    return generate_content(prompt, topic)


def generate_social(topic, tone):
    prompt = f"""
    You are a social media expert.

    Generate a social media post.

    Topic: {topic}
    Tone: {tone}

    Include:
    - Caption
    - Hashtags
    """
    return generate_content(prompt, topic)


hf_client = InferenceClient(token=os.getenv("HF_TOKEN"))

def generate_image(topic, tone, content_type):
    prompt = f"""
Create a high-quality marketing visual.

Topic/Product: {topic}
Tone: {tone}

Understand the topic and generate a relevant image:
- If it's a physical product → show product clearly
- If it's a service → show people using the service
- If it's digital → show app UI / dashboard style
- If it's abstract → use symbolic visual representation

Style Guidelines:
- Modern marketing poster
- Clean composition
- Professional layout
- Eye-catching visuals
- Social media ad style (Instagram/Facebook)

Quality:
- High resolution
- Realistic or semi-realistic
- No distorted text
- No irrelevant elements

Important:
- Image MUST directly reflect the topic
- Avoid random or unrelated objects

Generate visually meaningful marketing image.
"""

    prompt += f"\nMake sure the image matches this content type: {content_type}"

    try:
        image = hf_client.text_to_image(
            prompt,
            model="stabilityai/stable-diffusion-xl-base-1.0",
            negative_prompt="blurry, low quality, distorted, bad text, typo, unrealistic, messy, extra objects, random objects"
        )
        return image

    except Exception as e:
        st.error(f"Image generation failed: {str(e)}")
        return None

def refine_content(previous_output, user_instruction, tone, content_type):

    prompt = f"""
You are an expert marketing editor.

Here is the existing content:
{previous_output}

User wants the following improvement:
{user_instruction}

Instructions:
- Improve the content based on user instruction
- Keep it aligned with original topic
- Maintain tone: {tone}
- Maintain structure based on content type: {content_type}
- Make it more refined, clear and impactful
- Do NOT make it generic

Return improved version only.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text

# ---------------- STREAMLIT UI ---------------- #

st.set_page_config(page_title="Marketing Content Generator")

st.title("📈 AI Marketing Content Generator")

topic = st.text_input("Enter Marketing Topic")

tone = st.selectbox(
    "Select Tone",
    ["Professional", "Casual", "Persuasive"]
)

content_type = st.selectbox(
    "Select Content Type",
    ["Ad Copy", "Email", "Social Media Post"]
)

if st.button("Generate Content"):

    if topic:
        with st.spinner("Generating..."):

            # Generate TEXT
            if content_type == "Ad Copy":
                result = generate_ad(topic, tone)

            elif content_type == "Email":
                result = generate_email(topic, tone)

            else:
                result = generate_social(topic, tone)

            # Generate IMAGE
            st.info("Generating image... please wait ⏳")
            image = generate_image(topic, tone, content_type)
            
            # ✅ Save for refinement
            st.session_state.history.append({
                "type": "original",
                "topic": topic,
                "tone": tone,
                "content_type": content_type,
                "result": result,
                "image": image})
            
            if len(st.session_state.history) > MAX_HISTORY:
                st.session_state.history.pop(0)
            
            st.success("Content generated successfully ✅")

    else:
        st.warning("Please enter a topic")
        
# ---------------- REFINE SECTION ---------------- #

st.subheader("✏️ Refine Your Content & Image")

refine_prompt = st.text_input(
    "Enter changes (e.g., make it more premium, add urgency, dark theme image)"
)

if st.button("Refine Content & Image"):

    if refine_prompt and st.session_state.history:

        last = st.session_state.history[-1]

        with st.spinner("Refining..."):

            # ✅ Refine text
            refined_text = refine_content(
                last["result"],
                refine_prompt,
                last["tone"],
                last["content_type"]
            )

            # ✅ Refine image (very powerful trick)
            refined_image = generate_image(
                last["topic"] + " " + refine_prompt,
                last["tone"],
                last["content_type"]
            )

            st.session_state.history.append({
                "type": "refined",
                "topic": last["topic"],
                "tone": last["tone"],
                "content_type": last["content_type"],
                "result": refined_text,
                "image": refined_image})
            
            if len(st.session_state.history) > MAX_HISTORY:
                st.session_state.history.pop(0)
            
            st.success("Refined successfully ✨")
        
# ---------------- DISPLAY ALL HISTORY (CHAT STYLE) ---------------- #

st.subheader("💬 Conversation History")

for i, item in enumerate(st.session_state.history):

    st.markdown("---")

    refined_count = sum(1 for x in st.session_state.history[:i+1] if x["type"] == "refined")

    if item["type"] == "original":
        st.markdown("### 🟢 Original Output")
    else:
        st.markdown(f"### ✨ Refined Version {refined_count}")

    st.markdown("#### 📄 Content:")
    st.markdown(item["result"])

    st.markdown("#### 🖼️ Image:")
    if item["image"]:
        st.image(item["image"])

        # Download button
        buf = BytesIO()
        item["image"].save(buf, format="PNG")

        st.download_button(
            label=f"⬇️ Download Image {i}",
            data=buf.getvalue(),
            file_name=f"marketing_image_{i}.png",
            mime="image/png",
            key=f"download_{i}"
        )