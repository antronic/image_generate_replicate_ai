from dotenv import load_dotenv
import pandas as pd
import replicate

from concurrent.futures import ThreadPoolExecutor
import os

load_dotenv()  # take environment variables from .env.

# model = "ideogram-ai/ideogram-v2a-turbo"
# model = "black-forest-labs/flux-kontext-pro"
model = "runwayml/gen4-image"

prompt = """
A flat vector-style illustration of a man standing.
He has short dark hair, light brown skin, and a neutral facial expression with clearly visible black oval eyes, simple nose, and small mouth. He wears a plain gray short-sleeve t-shirt, dark red pants, and black shoes.
The style is minimal, 2D, cartoon-like, clean lines, muted colors, and a plain light background.
The pose is neutral, facial expression is neutral not smiling, tall, full-body, oblique side.
The illustration must include face details.
"""

base_prompt = """
Scene: White background, full body, flat colors, minimal, vector style, plain background.
Mood: Neutral, no feeling, no emotion, no smile.
Position: Correct position, standing straight, one arm extended, the other arm relaxed. Turned slightly to the right side, full body visible.
Other character: Include other character and object, if mentioned in the prompt. but if not mentioned, do not include and exclude from base image.
"""

# Stand with one extended arm, Holding a trash bag over a bin
# prompt = """
# **Action:** Replace current facial mood with:
# Not smiling, very neutral, no emotion, no feeling, blank expression, straight face, poker face, deadpan, expressionless, impassive, unexpressive, vacant, wooden, inexpressive.
# Mouth: Closed mouth, straight line, neutral lips, relaxed lips, not smiling, not frowning.
# Arm: Down by side, relaxed, not tense, not stiff, natural position.
# """

# **Action:** Replace current acction with:
# Stand still, looking up watching the golden ticket fly away, golden ticket flying away. Mood: Sad, disappointed, frustrated, upset, regretful, longing, wistful.
# The facial expression needs to be aligned with the action and feeling.

# base_character_url = "https://replicate.delivery/xezq/d5GdIEJ17ha2H9nGe7s8IwRYeFIeBJ6JSjAD7rV95frpQCUVB/tmp8c592e6c.jpg"
base_character_url = "https://replicate.delivery/xezq/a3b1Dp0ELCILKREjiYC6Mqkbrcy4UoqXkpRGaKqFfpLpdgqKA/tmpwr0qidij.jpg"

def generate_image(type, prompt, base_action_url):
    input_image = base_character_url

    if (type == "from_base_character"):
        input_image = base_character_url
    elif (type == "from_action_character"):
        input_image = None
        input_image = base_action_url

    output = replicate.run(
        model,
        input={
            # "prompt": prompt,
            "prompt": base_prompt + ". " + prompt,
            # "input_image": "https://replicate.delivery/xezq/d5GdIEJ17ha2H9nGe7s8IwRYeFIeBJ6JSjAD7rV95frpQCUVB/tmp8c592e6c.jpg",
            # "input_image": "https://replicate.delivery/xezq/gxMOy7VI1eVwJyns1BWI4JTLfNnhibVn4bVviYJl4TACvAVVA/tmput5jufg3.jpg",
            # "input_image": input_image,
            "reference_images": [input_image],
            "output_format": "jpg",
            "aspect_ratio": "4:3",
          },
    )

    return output


def read_prompts_from_csv(file_path):
    df = pd.read_csv(file_path)
    data = df.to_dict(orient='records')

    return data

def test_print(input):
    print(input)

def write_to_file(file_path, content):
    with open(file_path, 'wb') as file:
        file.write(content)

def get_file_ext(url):
    return url.split(".")[-1]

process_count = 0

def excecute_task(row):
    global process_count
    process_count += 1
    print(f"Thread: {process_count}")

    rowId = row['id']
    literal_action = row['literal_action']
    abstract_action = row['abstract_action']
    # Generate prompts for both actions
    literal_action_prompt = row['literal_action_prompt']
    abstract_action_prompt = row['abstract_action_prompt']

    print(f"Processing: {literal_action}, {abstract_action}")

    # Call the image generation function with the extracted values
    print("Generating literal action image...")
    literal_action_output = generate_image("from_base_character", literal_action_prompt, "")
    print("Generating abstract action image...")
    abstract_action_output = generate_image("from_action_character", abstract_action_prompt, literal_action_output.url)

    print("-----")
    print("Literal Action: ", literal_action, " | URL: ", literal_action_output.url)
    print("Abstract Action: ", abstract_action, " | URL: ", abstract_action_output.url)

    literal_file_ext = get_file_ext(literal_action_output.url)
    abstract_file_ext = get_file_ext(abstract_action_output.url)

    base_directory = "output/images"
    os.makedirs(base_directory, exist_ok=True)

    literal_action_filename = f"{base_directory}/{rowId}_{literal_action}.{literal_file_ext}"
    abstract_action_filename = f"{base_directory}/{rowId}_{abstract_action}.{abstract_file_ext}"

    print("Downloading literal action image...")
    write_to_file(literal_action_filename, literal_action_output.read())
    print("Downloading abstract action image...")
    write_to_file(abstract_action_filename, abstract_action_output.read())

    return {
        "id": rowId,
        "literal_action": literal_action,
        "literal_action_url": literal_action_output.url,
        "abstract_action": abstract_action,
        "abstract_action_url": abstract_action_output.url,
        "literal_action_filename": literal_action_filename,
        "abstract_action_filename": abstract_action_filename
    }

tasks = []

if __name__ == "__main__":
    # Prepare tasks from CSV
    data = read_prompts_from_csv("data/sample_data.csv")
    for p in data:
        tasks.append(p)

    results = []

    # Create threads for each task
    with ThreadPoolExecutor(max_workers=100) as executor:
      print("Using ThreadPoolExecutor with max_workers=100")
      print(f"Total tasks to process: {len(tasks)}")
      # Execute tasks and collect results as they complete
      results = list(executor.map(excecute_task, tasks))

    # Save results to a CSV file
    df = pd.DataFrame(results, columns=["id", "literal_action", "literal_action_url", "abstract_action", "abstract_action_url", "literal_action_filename", "abstract_action_filename"])
    df.to_csv("output/output_data.csv", index=False)

    print(f"\nCompleted! Processed {len(results)} images.")