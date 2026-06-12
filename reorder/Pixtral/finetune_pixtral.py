import os
import json
import base64
import time
from tqdm import tqdm
import dotenv
from mistralai import Mistral

# Load environment variables
dotenv.load_dotenv()

# Initialize Mistral client
client = Mistral(api_key=os.environ.get("MISTRAL_API_KEY"))

def image_file_to_base64(path):
    """Convert an image file to a base64-encoded string with a data URI header"""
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

def iter_ndjson_in_chunks(json_path, chunk_size=1000):
    """Read NDJSON file in chunks to handle large datasets"""
    with open(json_path, 'r', encoding='utf-8') as f:
        chunk = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                chunk.append(obj)
                if len(chunk) == chunk_size:
                    yield chunk
                    chunk = []
            except json.JSONDecodeError as e:
                print(f"Error parsing JSON line: {e}")
                continue
        if chunk:
            yield chunk

def prepare_training_data(json_path, image_dir, output_file, max_samples=None):
    """
    Convert your dataset to Mistral's fine-tuning format
    """
    training_data = []
    processed_count = 0
    
    print("Preparing training data...")
    
    for chunk in iter_ndjson_in_chunks(json_path, chunk_size=1000):
        if max_samples and processed_count >= max_samples:
            break
            
        for item in tqdm(chunk, desc=f"Processing chunk (Total: {processed_count})"):
            if max_samples and processed_count >= max_samples:
                break
                
            try:
                img_name = item.get("img_name")
                if not img_name:
                    continue
                
                img_path = os.path.join(image_dir, img_name)
                if not os.path.exists(img_path):
                    print(f"Image not found: {img_path}")
                    continue
                
                # Get the ordered text as target
                ordered_text = " ".join(item.get("ordered_src_doc", item.get("src_word_list", [])))
                
                # Create training example in Mistral format
                training_example = {
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are an OCR assistant. For every provided image, extract the text in the correct reading order. Return your answer as a plain text string."
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": image_file_to_base64(img_path)
                                    }
                                },
                                {
                                    "type": "text",
                                    "text": "Please extract the ordered text from this image."
                                }
                            ]
                        },
                        {
                            "role": "assistant",
                            "content": f"Ordered Text output: {ordered_text}"
                        }
                    ]
                }
                
                training_data.append(training_example)
                processed_count += 1
                
            except Exception as e:
                print(f"Error processing item: {e}")
                continue
    
    print(f"Prepared {len(training_data)} training examples")
    
    # Save training data to JSONL file
    with open(output_file, 'w', encoding='utf-8') as f:
        for example in training_data:
            f.write(json.dumps(example) + '\n')
    
    return output_file, len(training_data)

def upload_training_file(file_path):
    """Upload training file to Mistral"""
    print(f"Uploading training file: {file_path}")
    
    with open(file_path, "rb") as f:
        uploaded_file = client.files.upload(
            file={
                "file_name": os.path.basename(file_path),
                "content": f.read(),
            }
        )
    
    print(f"File uploaded successfully. File ID: {uploaded_file.id}")
    return uploaded_file.id

def create_fine_tuning_job(training_file_id, model_name="mistral-ocr-latest", suffix=None):
    """Create a fine-tuning job"""
    print("Creating fine-tuning job...")
    
    job_params = {
        "model": model_name,
        "training_files": [{"file_id": training_file_id, "weight": 1}],
        "hyperparameters": {
            "training_steps": 100,  # Adjust based on your dataset size
            "learning_rate": 1e-5,
            "warmup_fraction": 0.05,
        }
    }
    
    if suffix:
        job_params["suffix"] = suffix
    
    job = client.fine_tuning.jobs.create(**job_params)
    
    print(f"Fine-tuning job created successfully. Job ID: {job.id}")
    return job

def monitor_fine_tuning_job(job_id, check_interval=60):
    """Monitor the fine-tuning job progress"""
    print(f"Monitoring fine-tuning job: {job_id}")
    
    while True:
        job = client.fine_tuning.jobs.get(job_id=job_id)
        print(f"Job Status: {job.status}")
        
        if job.status in ["SUCCESS", "FAILED", "CANCELLED"]:
            print(f"Fine-tuning job completed with status: {job.status}")
            if job.status == "SUCCESS":
                print(f"Fine-tuned model ID: {job.fine_tuned_model}")
            return job
        
        print(f"Job still running... Checking again in {check_interval} seconds")
        time.sleep(check_interval)

def test_fine_tuned_model(model_id, test_image_path):
    """Test the fine-tuned model with a sample image"""
    print(f"Testing fine-tuned model: {model_id}")
    
    messages = [
        {
            "role": "system",
            "content": "You are an OCR assistant. For every provided image, extract the text in the correct reading order. Return your answer as a plain text string."
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_file_to_base64(test_image_path)
                    }
                },
                {
                    "type": "text",
                    "text": "Please extract the ordered text from this image."
                }
            ]
        }
    ]
    
    response = client.chat.complete(
        model=model_id,
        messages=messages,
        temperature=0.0,
        max_tokens=8192
    )
    
    return response.choices[0].message.content.strip()

def main():
    # Configuration
    train_json_path = r"D:\Data\train_dataset.json"  # Adjust path as needed
    train_img_dir = r"D:\Data\output_train_img"      # Adjust path as needed
    training_file_path = "pixtral_training_data.jsonl"
    max_training_samples = 1000  # Adjust based on your needs and budget
    
    print("Starting Pixtral 12B fine-tuning process...")
    
    # Step 1: Prepare training data
    training_file, num_samples = prepare_training_data(
        train_json_path, 
        train_img_dir, 
        training_file_path,
        max_samples=max_training_samples
    )
    
    print(f"Training data prepared: {num_samples} samples in {training_file}")
    
    # Step 2: Upload training file
    training_file_id = upload_training_file(training_file)
    
    # Step 3: Create fine-tuning job
    job = create_fine_tuning_job(
        training_file_id, 
        model_name="pixtral-12b-latest",
        suffix="ocr-reorder"  # Optional suffix for your model
    )
    
    # Step 4: Monitor the job
    completed_job = monitor_fine_tuning_job(job.id)
    
    # Step 5: Test the fine-tuned model (if successful)
    if completed_job.status == "SUCCESS":
        print(f"\nFine-tuning completed successfully!")
        print(f"Your fine-tuned model ID: {completed_job.fine_tuned_model}")
        
        # Optional: Test with a sample image
        # test_image_path = "path/to/test/image.png"
        # if os.path.exists(test_image_path):
        #     result = test_fine_tuned_model(completed_job.fine_tuned_model, test_image_path)
        #     print(f"Test result: {result}")
    else:
        print(f"Fine-tuning failed with status: {completed_job.status}")

def list_fine_tuning_jobs():
    """List all fine-tuning jobs"""
    jobs = client.fine_tuning.jobs.list()
    for job in jobs.data:
        print(f"Job ID: {job.id}, Status: {job.status}, Model: {job.model}")
        if job.fine_tuned_model:
            print(f"  Fine-tuned model: {job.fine_tuned_model}")

def validate_training_data(file_path, sample_size=5):
    """Validate the format of training data"""
    print(f"Validating training data format in {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= sample_size:
                break
            try:
                data = json.loads(line)
                print(f"Sample {i+1}:")
                print(f"  Messages: {len(data.get('messages', []))}")
                print(f"  First message role: {data['messages'][0]['role'] if data.get('messages') else 'N/A'}")
                print(f"  Has image: {'image_url' in str(data)}")
                print()
            except json.JSONDecodeError as e:
                print(f"Invalid JSON on line {i+1}: {e}")

if __name__ == "__main__":
    # Uncomment the function you want to run
    
    # Run the main fine-tuning process
    main()
    
    # Or validate your training data format first
    # validate_training_data("pixtral_training_data.jsonl")
    
    # Or list existing fine-tuning jobs
    # list_fine_tuning_jobs()