# ocr_batch1.py
import os
import base64
import json
import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration

print(" ==================== STARTING BATCH 2 ====================")

# Optionally, retrieve your Hugging Face token from an environment variable.
hf_token = os.environ.get("HF_TOKEN")   # instead of hardcoding

# Define the model identifier.
model_id = "google/gemma-3-12b-it"

# Load the model and processor; include use_auth_token if the model is gated.
model = Gemma3ForConditionalGeneration.from_pretrained(
    model_id,
    device_map="auto",
    use_auth_token=hf_token
).eval()

processor = AutoProcessor.from_pretrained(
    model_id,
    use_auth_token=hf_token
)

# Helper function to convert an image file to a base64-encoded string with a data URI header.
def image_file_to_base64(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in ['.jpg', '.jpeg']:
        mime_type = "image/jpeg"
    elif ext == '.png':
        mime_type = "image/png"
    else:
        mime_type = "application/octet-stream"
    with open(path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"

# insert your few‑shot `messages` list here (unchanged)...
messages = [
    {
        "role": "system",
        "content": [{
            "type": "text",
            "text": (
                "You are an OCR assistant. For every provided image, extract the text in the correct reading order. "
                "Return your answer as a plain text string exactly as demonstrated in the examples."
            )
        }]
    },
    # Few-shot Example 3
    {
        "role": "user",
        "content": [{
            "type": "image",
            "image": image_file_to_base64("/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/output_train_img/doc_00c51cec52464b73f2a850591b7e5457fc5d2de1.page_2.png")
        }]
    },
    {
        "role": "assistant",
        "content": [{
            "type": "text",
            "text": (
                "Ordered Text output: NAME OF PROJECT: ______________________________________________________ PROJECT DESCRIPTION "
                "Most project team members are so close to a project that they have difficulty describing their project in simple terms. "
                "It is important to be able to describe your project in three-to-four sentences that will convey the opportunity and the benefit. "
                "Your project description should include the: • Name of your project. • The problem it is trying to solve. • The benefit of solving the problem (save money, save time, more effective, etc.). "
                "• The specific audience whose lives will improve because of it • How the audience(s) endeavors will improve. • The hoped-for benefit to UC Berkeley if the project is successful. "
                "The description should have the following structure. (Name of Project) will enable UC Berkeley to (benefit) by (problem it will solve). "
                "When successfully completed, (audience) will become more effective by (anticipated improvement). YOUR PROJECT DESCRIPTION: "
                "AUDIENCES Below is a list of campus groups to consider when developing your communication plan."
            )
        }]
    },
    # Few-shot Example 6
    {
        "role": "user",
        "content": [{
            "type": "image",
            "image": image_file_to_base64("/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/output_train_img/doc_0a1ea1410d79980d9a21d3e0bd16d1c920deccff.page_15.png")
        }]
    },
    {
        "role": "assistant",
        "content": [{
            "type": "text",
            "text": (
                "Ordered Text output: deems it necessary, use the national research facilities to conduct research. 5A. Research institutions (1) "
                "The Minister may, after consultation with the Foundation, declare by notice in the Gazette an institution conducting research, as a research institution and eligible to receive grant funding from the Foundation. "
                "(2) The Minister may, after consultation with the Foundation, and subject to the provisions of the Promotion of Administrative Justice Act, 2000, "
                "by notice in the Gazette, withdraw a declaration of an institution as a research institution. 6. Board of Foundation (1) The Foundation acts through a board "
                "consisting of- (a) subject to subsection (2)- (i) a chairperson, appointed by the Minister; (ii) not fewer than nine and national research facilities. "
                "(7) The Foundation may, when it a national research facilities to conduct research. 5A. Research institutions (1) The Minister may, after consultation with the Foundation, "
                "declare by notice in the Gazette an institution conducting research, as a research institution and eligible to receive grant funding from the Foundation. "
                "(2) The Minister may, after consultation with the Foundation, and subject to the provisions of the Promotion of Administrative Justice Act, 2000, "
                "by notice in the Gazette, withdraw a declaration of an institution as a research institution. 6. Board of Foundation (1) The Foundation acts through a board "
                "consisting of- (a) subject to subsection (2)- (i) a chairperson, appointed determination. (MOVE THIS TO SECTION 23) (6) Insert new (cA) investigating and assessing "
                "the need for new or additional national research facilities or the withdrawal of an existing national research facility, and make recommendations to the Minister; "
                "(cB) incubating a qualifying research institution prior to its declaration as a national research facility; Insert after 5A (1) (1A) The Foundation may independently "
                "investigate and assess the need for the declaration for an institution conducting research, as research institution eligible to receive grant funding from"
            )
        }]
    },
    # Few-shot Example 9
    {
        "role": "user",
        "content": [{
            "type": "image",
            "image": image_file_to_base64("/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/output_train_img/doc_00aff3757f87ebdfa666e19cda073e0d3a30943c.page_2.png")
        }]
    },
    {
        "role": "assistant",
        "content": [{
            "type": "text",
            "text": (
                "Ordered Text output: The Class of 2019, 2020, 2021 and 2022 fell below in both GRE scores in relation to national averages. "
                "In identified is that we struggle to meet the benchmark in relation to GRE scores, though we await most recent. The GPAs have a higher weighting than GRE in our admissions evaluation process. "
                "This can explain why GPAs but not the GREs. As class size has increased over the past 4 years, GRE scores have remained relatively CASPA benchmark averages. "
                "The admitted students tend to perform very well in our PA Program, consistently accordance with ARC-PA Standards and find employment. "
                "Presently, we do not intend to change our admissions applicants with higher GRE scores as our program becomes more well-known for producing highly qualified candidates. "
                "Overall, the HPU PA Program is partially meeting the program established goal of recruiting highly Outcome Measure B: Matriculated student prior healthcare experience. "
                "Benchmark: Matriculated student mean healthcare experience will be at least 1,000 hours and greater than average “Average” level of patient care/responsibility is 2 on a 1-4-point scale. "
                "Data: Class of 2019, Class of 2020, Class of 2021, Class of 2022, Class of 2023; Healthcare Experience – Average # of Hours: 3,370, 1,835, 3,231, 3082, 2803; "
                "Healthcare Experience – Median # of Hours: 2,153, 1,314, 1,990, 2269, 1760; Healthcare Responsibility Level: 2.09, 1.94, 2.11, 2.04, 2.10; Analysis: • HPU Class of 2019 "
                "attained both benchmarks related to healthcare experience. • HPU Class of 2020 attained the first benchmark (total hours) but fell just below the benchmark in average. "
                "• HPU Class of 2021 attained both benchmarks related to healthcare experience. • HPU Class of pf 2022 attained both benchmarks related to healthcare experience. "
                "• HPU Class of pf 2023 attained both benchmarks related to healthcare experience. Over the last five admission years, there has been a fluctuation of average and median "
                "healthcare experience responsibility. This is in contrast to the total number of applications to the PA program, which has increased."
            )
        }]
    },
    # Few-shot Example 10
    {
        "role": "user",
        "content": [{
            "type": "image",
            "image": image_file_to_base64("/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/output_train_img/doc_00b5005717fb8925b94ecc069b9ad4954590f125.page_14.png")
        }]
    },
    {
        "role": "assistant",
        "content": [{
            "type": "text",
            "text": (
                "Ordered Text output: Jose Rodriguez West Coast Burrito © Southern Foodways Alliance | www.southernfoodways.org 15 [0:10:11.7] Delerme: Okay, six. "
                "Wow. [0:10:12.9] Rodriguez: And all the customers, they come, so they’re welcome to try all the salsas they want with chips also. "
                "So we have chips and salsa bar so they can—we have avocado salsa—I mean guacamole, guacamole salsa. We have green tomatillo, red tomatillo. "
                "We have a spicy, we have chipotle. We have like six different kinds of salsas on the salsa bar, and people like it. The people like the salsa bar. "
                "The only thing that I’m trying to fix a little bit, because they’ve been making the salsas a little hot, so we are going to make them mild, "
                "just a little bit of spice, but not a lot, so that way, everybody can enjoy the salsa, you know. [0:10:53.4] Delerme: Okay. Okay, that’s fantastic. "
                "And how about your family? Does your family get involved here or is this just you that’s involved in the business? [0:11:00.9] Rodriguez: No. "
                "Actually, just my wife and me, so that’s the only— [0:11:10.0] Delerme: Oh, so she is too?"
            )
        }]
    },
    # Few-shot Example 11
    {
        "role": "user",
        "content": [{
            "type": "image",
            "image": image_file_to_base64("/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/output_train_img/doc_0b9be5e7ba92935cb1bde9b56ef1e88ed916f62f.page_3.png")
        }]
    },
    {
        "role": "assistant",
        "content": [{
            "type": "text",
            "text": (
                "Ordered Text output: SPOTLIGHT ON: THE NATIONAL COUNCIL ON STRENGTH AND FITNESS. We at the Uptown Athletic Club have partnered with the National Council on Fitness and Strength for two reasons: "
                "first, they are a member-driven organization of exercise professionals. They have multiple accredited credential programs, including those for personal training, "
                "strength coaching, and sport nutrition. And, they are based right here in sunny Florida! Here is some more information on the organization, with further information available at ncsf.org: "
                "Remember: For more information… ncsf.org. Love fitness? Why not join our team? Call 813-555-0029 for details."
            )
        }]
    },
    # Few-shot Example 12
    {
        "role": "user",
        "content": [{
            "type": "image",
            "image": image_file_to_base64("/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/output_train_img/doc_1b8eb781b84323d60172a1f9ec272b061508bc71.page_0.png")
        }]
    },
    {
        "role": "assistant",
        "content": [{
            "type": "text",
            "text": (
                "Ordered Text output: Maths Overview and Curriculum Links 2021-2022 Year 1 1 2 3 4 5 6 7 8 Autumn 1 7+2 Number: Place Value (within 10) "
                "Number: Addition and Subtraction (within 10) Autumn 2 7 Geometry: Shape Number: Place Value (within 20) Number: Addition and Subtraction (within 20) "
                "Spring 1 7 Number: Addition and Subtraction (within 20) Measurement: Length and Height) Number: Place Value (within 50) "
                "Spring 2 6 Number: Multiplication and Division Measurement: Weight and Volume Geometry: position and Direction "
                "Summer 1 5 Number: Place Value (within 100) Number: Fractions Summer 2 7 Measurement: Money Measurement: Time Consolidation"
            )
        }]
    },
    # Few-shot Example 13
    {
        "role": "user",
        "content": [{
            "type": "image",
            "image": image_file_to_base64("/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/output_train_img/doc_0cad041f9431eaf1876fdd47ae691e1e26dd888c.page_29.png")
        }]
    },
    {
        "role": "assistant",
        "content": [{
            "type": "text",
            "text": (
                "Ordered Text output: Philosophy and Ethics a Label the features of a to a a Christian church - Religious - Sikhism kirpans, single-edged Two throwing round "
                "A edged of types consists It the is the as in Challenge! Can you think of five different religious religions that might be seen in celebrations "
                "celebrated in the United Kingdom? Produce the UK? poster with information on what each one is about! Can you think of five different celebrations "
                "the the information on"
            )
        }]
    }
]


test_images_dir   = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/testset"
testset_json_path = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/testset_wo_label.json"
output_json_path  = "extracted_texts_batch2.json"

with open(testset_json_path, "r", encoding="utf-8") as fin, \
     open(output_json_path,   "a", encoding="utf-8") as fout:

    for idx, line in enumerate(fin):
        # Batch 1 → entries 0–250
        if idx < 251 or idx > 500:
            continue

        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue

        img_name = data.get("img_name")
        if not img_name:
            continue

        img_path = os.path.join(test_images_dir, img_name)
        if not os.path.exists(img_path):
            continue

        final_user_message = {
            "role": "user",
            "content": [
                {"type": "image", "image": image_file_to_base64(img_path)},
                {"type": "text",  "text": "Please extract the ordered text from this image following the demonstrated format."}
            ]
        }
        conversation = messages + [final_user_message]

        inputs = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(model.device, dtype=torch.bfloat16)
        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=500, do_sample=False)[0][input_len:]

        decoded = processor.decode(gen, skip_special_tokens=True).strip()

        json.dump({img_name: decoded}, fout, ensure_ascii=False)
        fout.write("\n")
        fout.flush()

        # free memory
        del inputs, gen, decoded
        torch.cuda.empty_cache()

print(" ==================== BATCH 2 PROCESSED ====================")
