from angloprojectbundle.integrations.content_understanding import extract_markdown, parse_content_understanding_result


def test_extract_markdown_from_top_level_result():
    assert extract_markdown({"markdown": "# Report"}) == "# Report"


def test_extract_markdown_from_first_content_item():
    result = {"contents": [{"markdown": "content markdown"}]}

    assert extract_markdown(result) == "content markdown"


def test_extract_markdown_from_field_value_string():
    result = {"contents": [{"fields": {"markdown": {"valueString": "field markdown"}}}]}

    assert extract_markdown(result) == "field markdown"


def test_extract_markdown_falls_back_to_content():
    assert extract_markdown({"content": "plain content"}) == "plain content"


def test_parse_content_understanding_result_detects_tables_and_quality_flags():
    result = {
        "markdown": "# Report\n\n<table><tr><td>Total</td></tr></table>",
        "pages": [{"pageNumber": 1}],
        "tables": [{"rowCount": 1}],
    }

    extraction = parse_content_understanding_result(result)

    assert extraction.markdown_chars > 0
    assert extraction.table_count == 1
    assert extraction.has_tables
    assert extraction.page_count == 1
    assert not extraction.is_empty_markdown
    assert extraction.is_short_markdown
    assert not extraction.missing_page_metadata


def test_parse_content_understanding_result_detects_visual_and_location_metadata():
    result = {
        "contents": [
            {
                "markdown": "Visual report",
                "fields": {
                    "figure": {"content": "Revenue chart"},
                    "image_document_id": {"valueString": "image-1"},
                    "locationMetadata": {
                        "pageNumber": 2,
                        "boundingPolygons": [[{"x": 1, "y": 1}, {"x": 2, "y": 2}]],
                    },
                },
            }
        ]
    }

    extraction = parse_content_understanding_result(result)

    assert extraction.figure_count == 1
    assert extraction.image_count == 1
    assert extraction.location_count == 1
    assert extraction.bounding_polygon_count == 1
    assert extraction.has_figures
    assert extraction.has_images
    assert extraction.has_location_metadata
    assert extraction.has_bounding_polygons


def test_parse_content_understanding_result_marks_empty_and_missing_page_metadata():
    extraction = parse_content_understanding_result({})

    assert extraction.is_empty_markdown
    assert not extraction.is_short_markdown
    assert extraction.missing_page_metadata
