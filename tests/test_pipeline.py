import copy

from pipeline.audio import spoken
from pipeline.build import chunks, when
from pipeline.scrape import cluster
from pipeline.write import convert, numbers, problems

SOURCE = "Fire at Havana port. The army of Cuba says 1,750 people fled and three ships burned, Maria Lopez reported."
BEAT = {"text": "Cuba says 1,750 people have fled a fire in the port of Havana after three ships burned there.", "place": "Havana", "zoom": "city", "emphasis": ["fled"], "animation": "fire",
        "animation_word": "fire", "animation_from": "", "number": "1,750", "number_before": "", "number_after": "people fled"}
STORY = {"countries": ["Cuba"], "photos": ["Havana harbor"], "beats": [BEAT, BEAT | {"text": "The army says it is still burning.", "number": "", "animation": "none"}]}


def test_good_story_passes_and_converts():
    assert problems(STORY, SOURCE) == []
    story = convert(STORY, {"title": "Fire", "source": "BBC", "url": "https://x"})
    assert story["countries"] == ["CU"]
    assert story["beats"][0]["stat"]["value"] == 1750


def test_invented_facts_are_found():
    for old, new, words in [("1,750", "1,900", "1900"), ("Cuba says", "Cuba and Rodriguez say", "rodriguez"), ("three", "four", "number 4")]:
        bad = copy.deepcopy(STORY)
        bad["beats"][0]["text"] = BEAT["text"].replace(old, new)
        assert any(words in p for p in problems(bad, SOURCE)), new
    lost = copy.deepcopy(STORY)
    lost["beats"][0]["place"] = "Atlantis"
    assert any("Atlantis" in p for p in problems(lost, SOURCE))


def test_numbers():
    assert numbers("83.7% of 14,000, and two.") == {"83.7", "14000", "2"}


def test_same_event_becomes_one_story():
    def item(t): return {"title": t, "summary": "", "age": 1, "source": t[:3]}
    groups = cluster([item("Cuba port hit by US strike"), item("US strike hits port in Cuba"), item("Serbia elects professor president"), item("Ebola cases rise in Congo")])
    assert sorted(map(len, groups)) == [1, 1, 2]


def test_captions_follow_the_voice():
    words = [{"w": w, "t": i * 0.3, "em": False} for i, w in enumerate("Iran says four oil tankers have hit mines, and more.".split())]
    got = chunks(words, 3.2)
    assert [w["w"] for c in got for w in c["words"]] == "Iran says four oil tankers have hit mines and more".split()
    assert all(len(c["words"]) <= 4 and a["end"] <= b["start"] for a, b in zip(got, got[1:]) for c in (a, b))
    assert when("tankers", words, 9) == 4 * 0.3 and when("zebra", words, 9) == 9


def test_spoken():
    assert spoken("$1.5 billion or 83.7%") == "1.5 billion dollars or 83.7 percent"
