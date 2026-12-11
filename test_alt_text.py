import json

from alt_text_pipeline import (
    build_prompt,
    caption_image,
    main,
    parse_model_reply,
    process_images,
    read_image_list,
    should_skip,
)

GOOD_REPLY = '{"alt_text": "A red bicycle against a brick wall.", "keywords": ["bicycle", "red", "wall"]}'


def make_image(tmp_path, name="photo.png"):
    path = tmp_path / name
    path.write_bytes(b"fake image bytes")
    return str(path)


# --- should_skip ---------------------------------------------------------------

def test_skips_files_with_skip_keywords_in_any_case():
    assert should_skip("images/Company_LOGO.png")
    assert should_skip("images/book_cover.jpg")


def test_skips_capitalised_exact_names_like_bulb_png():
    # The original script lowercased the file name but not "Bulb.png",
    # so this could never match.
    assert should_skip("art/Bulb.png")
    assert should_skip("art/ORNAMENT.png")


def test_keeps_normal_photos():
    assert not should_skip("images/chapter3_figure2.png")


def test_checks_only_the_file_name_not_the_folders():
    assert not should_skip("D:\\Archive\\covers\\figure1.png")  # folder says "covers"
    assert should_skip("D:\\Archive\\book\\cover1.png")


# --- read_image_list -----------------------------------------------------------

def test_read_image_list_ignores_blank_lines(tmp_path):
    lst = tmp_path / "list.txt"
    lst.write_text("a.png\n\n  \nb.jpg\n", encoding="utf-8")
    assert read_image_list(str(lst)) == ["a.png", "b.jpg"]


# --- build_prompt --------------------------------------------------------------

def test_prompt_contains_the_image_path_so_ollama_attaches_it():
    assert "D:\\pics\\a.png" in build_prompt("D:\\pics\\a.png")


# --- parse_model_reply ---------------------------------------------------------

def test_parses_plain_json():
    assert parse_model_reply(GOOD_REPLY) == {
        "alt_text": "A red bicycle against a brick wall.",
        "keywords": ["bicycle", "red", "wall"],
    }


def test_parses_json_wrapped_in_code_fences_and_extra_text():
    reply = "Sure! Here you go:\n```json\n" + GOOD_REPLY + "\n```\nHope that helps."
    assert parse_model_reply(reply)["alt_text"].startswith("A red bicycle")


def test_keywords_given_as_one_string_are_split_and_cleaned():
    reply = '{"alt_text": "A cat.", "keywords": "Cat, pet, CAT,  "}'
    assert parse_model_reply(reply)["keywords"] == ["cat", "pet"]


def test_keywords_are_capped_at_ten():
    kws = ", ".join(f"k{i}" for i in range(25))
    reply = '{"alt_text": "Many.", "keywords": "%s"}' % kws
    assert len(parse_model_reply(reply)["keywords"]) == 10


def test_unusable_replies_return_none():
    assert parse_model_reply(None) is None
    assert parse_model_reply("") is None
    assert parse_model_reply("I cannot describe this image.") is None
    assert parse_model_reply('{"alt_text": "", "keywords": []}') is None
    assert parse_model_reply('{"keywords": ["a"]}') is None
    assert parse_model_reply("{not valid json}") is None


# --- caption_image -------------------------------------------------------------

def test_caption_image_success(tmp_path):
    result = caption_image(make_image(tmp_path), runner=lambda prompt: GOOD_REPLY)
    assert result["status"] == "ok"
    assert result["keywords"] == ["bicycle", "red", "wall"]


def test_missing_file_is_an_error_and_the_model_is_never_called(tmp_path):
    calls = []
    result = caption_image(str(tmp_path / "nope.png"), runner=lambda p: calls.append(p))
    assert result["status"] == "error: file not found"
    assert calls == []


def test_unsupported_file_type_is_an_error_and_the_model_is_never_called(tmp_path):
    calls = []
    result = caption_image(make_image(tmp_path, "figure.eps"), runner=lambda p: calls.append(p))
    assert result["status"].startswith("error: unsupported type")
    assert calls == []


def test_model_failure_and_bad_reply_are_reported(tmp_path):
    img = make_image(tmp_path)
    assert caption_image(img, runner=lambda p: None)["status"] == "error: model call failed"
    assert caption_image(img, runner=lambda p: "no json here")["status"].startswith("error: could not read")


# --- process_images / main -----------------------------------------------------

def test_process_images_writes_json_and_counts(tmp_path):
    good = make_image(tmp_path, "figure1.png")
    logo = make_image(tmp_path, "logo.png")
    missing = str(tmp_path / "gone.png")
    lst = tmp_path / "list.txt"
    lst.write_text(f"{good}\n{logo}\n\n{missing}\n", encoding="utf-8")
    out = tmp_path / "out.json"

    counts = process_images(str(lst), str(out), runner=lambda p: GOOD_REPLY)

    assert counts == {"ok": 1, "error": 1, "skipped": 1}
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert [r["status"] for r in rows] == ["ok", "error: file not found"]
    assert rows[0]["keywords"] == ["bicycle", "red", "wall"]


def test_main_reports_a_missing_image_list(tmp_path):
    assert main([str(tmp_path / "nope.txt"), str(tmp_path / "out.json")]) == 2
