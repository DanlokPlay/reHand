import json


def save_json_data(filename, data):
    try:
        with open(filename, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        return True
    except Exception as error:
        print(f"Error saving data: {error}")
        return False
