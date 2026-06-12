import os
import base64
import json
import time
from tqdm import tqdm
import dotenv

# Load environment variables first
dotenv.load_dotenv()

# Alternative approach: Use direct Groq client instead of LangChain wrapper
try:
    from groq import Groq
    USE_DIRECT_GROQ = True
    print("Using direct Groq client to avoid LangChain Pydantic issues")
except ImportError:
    print("Direct Groq not available, falling back to LangChain")
    USE_DIRECT_GROQ = False
    
    # Try importing with specific order to avoid Pydantic issues
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    
    from langchain_groq import ChatGroq
    from langchain.schema.messages import HumanMessage, SystemMessage, AIMessage

# Helper function to convert an image file to a base64-encoded string with a data URI header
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

# Initialize client based on what's available
if USE_DIRECT_GROQ:
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    MODEL_NAME = "meta-llama/llama-4-maverick-17b-128e-instruct"
else:
    client = ChatGroq(
        api_key=os.environ.get("GROQ_API_KEY"),
        model_name="meta-llama/llama-4-maverick-17b-128e-instruct"
    )

# System message content
system_message_content = (
    "You are an OCR assistant. For every provided image, extract the text in the correct reading order. "
    "Return your answer as a plain text string exactly as demonstrated in the examples."
)

# Define few-shot examples with their expected outputs
few_shot_examples = [
    {
        "image_path": r"D:\\Data\\output_train_img\\doc_00c51cec52464b73f2a850591b7e5457fc5d2de1.page_2.png",
        "expected_output": (
            "Ordered Text output: NAME OF PROJECT: ______________________________________________________ PROJECT DESCRIPTION "
            "Most project team members are so close to a project that they have difficulty describing their project in simple terms. "
            "It is important to be able to describe your project in three-to-four sentences that will convey the opportunity and the benefit. "
            "Your project description should include the: • Name of your project. • The problem it is trying to solve. • The benefit of solving the problem (save money, save time, more effective, etc.). "
            "• The specific audience whose lives will improve because of it • How the audience(s) endeavors will improve. • The hoped-for benefit to UC Berkeley if the project is successful. "
            "The description should have the following structure. (Name of Project) will enable UC Berkeley to (benefit) by (problem it will solve). "
            "When successfully completed, (audience) will become more effective by (anticipated improvement). YOUR PROJECT DESCRIPTION: "
            "AUDIENCES Below is a list of campus groups to consider when developing your communication plan."
        )
    },
    {
        "image_path": r"D:\\Data\\output_train_img\\doc_0a1ea1410d79980d9a21d3e0bd16d1c920deccff.page_15.png",
        "expected_output": (
            "Ordered Text output: deems it necessary, use the national research facilities to conduct research. 5A. Research institutions (1) "
            "The Minister may, after consultation with the Foundation, declare by notice in the Gazette an institution conducting research, as a research institution and eligible to receive grant funding from the Foundation. "
            "(2) A research institution shall be registered in terms of section 13 and regulated in terms of this Act. (3) Grant funding provided to a research institution in terms of subsection (1) shall be used by such research institution for conducting research in the national interest. "
            "(4) A research institution may conduct research as a contractor or agent of any organ of state or may conduct research for any private entity. "
            "(5) A research institution may enter into agreements with any person to conduct research. 5B. Funds for research institutions "
            "(1) A research institution shall be funded— (a) from funds appropriated by Parliament for such purpose; (b) from levies and fees collected in terms of this Act; and (c) from any other source of funding. "
            "(2) A research institution may charge fees for research conducted by it. (3) A research institution may, with the approval of the Minister, establish and operate a fund for research purposes."
        )
    },
    {
        "image_path": r"D:\\Data\\output_train_img\\doc_00aff3757f87ebdfa666e19cda073e0d3a30943c.page_2.png",
        "expected_output": (
            "Ordered Text output: The Class of 2019, 2020, 2021 and 2022 fell below in both GRE scores in relation to national averages. "
            "In identified is that we struggle to meet the benchmark in relation to GRE scores, though we await most recent. The GPAs have a higher weighting than GRE in our admissions evaluation process. "
            "This can explain why GPAs but not the GREs. As class size has increased over the past 4 years, GRE scores have remained relatively CASPA benchmark averages. "
            "The admitted students tend to perform very well in our PA Program, consistently accordance with ARC-PA Standards and find employment. "
            "Presently, we do not intend to change our admissions applicants with higher GRE scores as our program becomes more well-known for producing highly qualified candidates. "
            "Overall, the HPU PA Program is partially meeting the program established goal of recruiting highly Outcome Measure B: Matriculated student prior healthcare experience. "
            "Benchmark: Matriculated student mean healthcare experience will be at least 1,000 hours and greater than average Average level of patient care/responsibility is 2 on a 1-4-point scale. "
            "Data: Class of 2019, Class of 2020, Class of 2021, Class of 2022, Class of 2023; Healthcare Experience – Average # of Hours: 3,370, 1,835, 3,231, 3082, 2803; "
            "Healthcare Experience – Median # of Hours: 2,153, 1,314, 1,990, 2269, 1760; Healthcare Responsibility Level: 2.09, 1.94, 2.11, 2.04, 2.10; Analysis: • HPU Class of 2019 "
            "attained both benchmarks related to healthcare experience. • HPU Class of 2020 attained the first benchmark (total hours) but fell just below the benchmark in average. "
            "• HPU Class of 2021 attained both benchmarks related to healthcare experience. • HPU Class of pf 2022 attained both benchmarks related to healthcare experience. "
            "• HPU Class of pf 2023 attained both benchmarks related to healthcare experience. Over the last five admission years, there has been a fluctuation of average and median "
            "healthcare experience responsibility. This is in contrast to the total number of applications to the PA program, which has increased."
        )
    },
    {
        "image_path": r"D:\\Data\\output_train_img\\doc_00b5005717fb8925b94ecc069b9ad4954590f125.page_14.png",
        "expected_output": (
            "Ordered Text output: Jose Rodriguez West Coast Burrito © Southern Foodways Alliance | www.southernfoodways.org 15 [0:10:11.7] Delerme: Okay, six. "
            "Wow. [0:10:12.9] Rodriguez: And all the customers, they come, so they're welcome to try all the salsas they want with chips also. "
            "So we have chips and salsa bar so they can—we have avocado salsa—I mean guacamole, guacamole salsa. We have green tomatillo, red tomatillo. "
            "We have a spicy, we have chipotle. We have like six different kinds of salsas on the salsa bar, and people like it. The people like the salsa bar. "
            "The only thing that I'm trying to fix a little bit, because they've been making the salsas a little hot, so we are going to make them mild, "
            "just a little bit of spice, but not a lot, so that way, everybody can enjoy the salsa, you know. [0:10:53.4] Delerme: Okay. Okay, that's fantastic. "
            "And how about your family? Does your family get involved here or is this just you that's involved in the business? [0:11:00.9] Rodriguez: No. "
            "Actually, just my wife and me, so that's the only— [0:11:10.0] Delerme: Oh, so she is too?"
        )
    }
]

# Function to perform OCR using direct Groq client
def perform_ocr_direct_groq(image_path):
    messages = [{"role": "system", "content": system_message_content}]
    
    # Add few-shot examples
    for example in few_shot_examples:
        if os.path.exists(example["image_path"]):
            messages.extend([
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": image_file_to_base64(example["image_path"])}
                        }
                    ]
                },
                {"role": "assistant", "content": example["expected_output"]}
            ])
    
    # Add current image
    messages.append({
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {"url": image_file_to_base64(image_path)}
            },
            {
                "type": "text",
                "text": "Please extract the ordered text from this image following the demonstrated format shown."
            }
        ]
    })
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=4000,
        temperature=0.1
    )
    
    return response.choices[0].message.content.strip()

# Function to perform OCR using LangChain Groq
def perform_ocr_langchain_groq(image_path):
    conversation = [SystemMessage(content=system_message_content)]
    
    # Add few-shot examples
    for example in few_shot_examples:
        if os.path.exists(example["image_path"]):
            conversation.extend([
                HumanMessage(content=[{
                    "type": "image_url",
                    "image_url": {"url": image_file_to_base64(example["image_path"])}
                }]),
                AIMessage(content=example["expected_output"])
            ])
    
    # Add current image
    conversation.append(HumanMessage(content=[
        {
            "type": "image_url",
            "image_url": {"url": image_file_to_base64(image_path)}
        },
        {
            "type": "text",
            "text": "Please extract the ordered text from this image following the demonstrated format shown."
        }
    ]))
    
    response = client.invoke(conversation)
    return response.content.strip()

# Main OCR function
def perform_ocr_with_examples(image_path):
    if USE_DIRECT_GROQ:
        return perform_ocr_direct_groq(image_path)
    else:
        return perform_ocr_langchain_groq(image_path)

# Define the location of the test images and the JSON file listing them
test_images_dir = r"D:\\TestData\\testset"
testset_json_path = r"D:\\TestData\\testset_wo_label.json"

# Dictionary to store the OCR results
extracted_texts = {}

# Process each image listed in the testset JSON file
with open(testset_json_path, "r", encoding="utf-8") as f:
    for line in f:
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            print(f"Skipping invalid JSON line: {line}")
            continue

        # Extract the image file name from the key "img_name"
        img_name = data.get("img_name")
        if not img_name:
            continue

        # Build the full path to the image file
        img_path = os.path.join(test_images_dir, img_name)
        if not os.path.exists(img_path):
            print(f"Image not found: {img_path}")
            continue

        print(f"Processing {img_name}...")

        try:
            # Perform OCR
            decoded_output = perform_ocr_with_examples(img_path)
            
            # Store the extracted text in the result dictionary
            extracted_texts[img_name] = decoded_output
            print(f"Extracted text for {img_name}:\n{decoded_output}\n{'-'*40}")
            
            # Add a small delay to avoid rate limits
            time.sleep(1)
            
        except Exception as e:
            print(f"Error processing {img_name}: {str(e)}")

# Save all OCR outputs into a JSON file
output_json_path = "extracted_texts_llama_testdata.json"
with open(output_json_path, "w", encoding="utf-8") as json_file:
    json.dump(extracted_texts, json_file, indent=4)

print(f"All extracted texts have been saved to {output_json_path}.")