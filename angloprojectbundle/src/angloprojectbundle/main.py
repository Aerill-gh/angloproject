from angloprojectbundle.config import get_settings
from angloprojectbundle.content_understanding import (
    ContentUnderstandingConfig,
    analyze_file,
    extract_markdown,
    save_result,
)


def main() -> None:
    settings = get_settings()

    config = ContentUnderstandingConfig(
        endpoint=settings.content_understanding_endpoint,
        key=settings.content_understanding_key,
    )

    result = analyze_file(
        file_path="data/3463550.pdf",
        config=config,
    )

    markdown = extract_markdown(result)

    print("=" * 80)
    print("MARKDOWN PREVIEW")
    print("=" * 80)
    print(markdown[:2000])

    save_result(result, "outputs/content_understanding_result.json")


if __name__ == "__main__":
    main()