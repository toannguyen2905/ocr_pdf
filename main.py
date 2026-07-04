from pathlib import Path


def main() -> None:
    current_folder = Path.cwd()

    for file_path in current_folder.rglob("*"):
        if file_path.is_file() and file_path.name.endswith(".Identifier"):
            file_path.unlink()
            print(f"Đã xóa: {file_path.relative_to(current_folder)}")


if __name__ == "__main__":
    main()
