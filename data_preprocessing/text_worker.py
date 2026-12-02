import json
import yaml
import logging
from datetime import datetime


def add_info_logging(text_info, type_logger="work_logger"):
    current_time = datetime.now()
    str_time = current_time.strftime("%H:%M")
    if type_logger == "work_logger":
        logger = logging.getLogger("work_logger")
        logger.info(f"time:  {str_time} {text_info}")
    elif type_logger == "result_logger":
        logger = logging.getLogger("result_logger")
        logger.info(f"time:  {str_time} {text_info}")


def json_reader(path):
    with open(path, 'r') as read_file:
        return json.load(read_file)


def json_save(current_dict, path):
    with open(path, 'w') as json_file:
        json.dump(current_dict, json_file)

def yaml_reader(path):
    with open(path, "r") as read_file:
        return yaml.safe_load(read_file)


def yaml_save(current_dict, path):
    with open(path, "w") as file:
        yaml.dump(current_dict, file, default_flow_style=False, allow_unicode=True)


def parse_txt_file(filepath):
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    data = {}
    current_label = None
    points = []

    for line in lines[1:]:  # skip the first line: it is the case name
        if not any(c.isdigit() for c in line):  # a header (e.g. R, NCI, etc.)
            if current_label and points:
                data[current_label] = points
            current_label = line
            points = []
        else:
            coords = list(map(float, line.split()))
            points.append(coords)

    if current_label and points:
        data[current_label] = points  # add the last group

    return data
