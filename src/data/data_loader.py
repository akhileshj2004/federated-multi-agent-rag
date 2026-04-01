from typing import List
import os

def load_parallel_text_data(file_paths: List[str]) -> List[List[str]]:
    """
    Load parallel text data from specified file paths.

    Args:
        file_paths (List[str]): List of file paths to load data from.

    Returns:
        List[List[str]]: A list of lists containing lines from each file.
    """
    data = []
    for file_path in file_paths:
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as file:
                lines = file.readlines()
                data.append([line.strip() for line in lines])
        else:
            raise FileNotFoundError(f"The file {file_path} does not exist.")
    return data

def save_parallel_text_data(data: List[List[str]], output_paths: List[str]) -> None:
    """
    Save parallel text data to specified output paths.

    Args:
        data (List[List[str]]): A list of lists containing lines to save.
        output_paths (List[str]): List of output file paths.
    """
    for output_path, lines in zip(output_paths, data):
        with open(output_path, 'w', encoding='utf-8') as file:
            for line in lines:
                file.write(f"{line}\n")