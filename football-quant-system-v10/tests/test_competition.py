from app.competition import classify_competition, model_route


def test_domestic_leagues_are_individually_routed():
    epl=classify_competition("English Premier League")
    laliga=classify_competition("La Liga")
    assert epl["tier1"]=="LEAGUE"
    assert epl["model_key"]=="league:ENG_PL"
    assert laliga["model_key"]=="league:ESP_LALIGA"
    assert epl["model_key"]!=laliga["model_key"]


def test_domestic_cup_and_european_club_competition_differ():
    fa=classify_competition("English FA Cup")
    europa=classify_competition("UEFA Europa League")
    assert fa["tier1"]=="DOMESTIC_CUP"
    assert europa["tier1"]=="CONTINENTAL_CLUB"
    assert fa["sport_scope"]==europa["sport_scope"]=="club"


def test_national_tournaments_are_not_club_competitions():
    wc=classify_competition("世界杯")
    euro=classify_competition("欧洲杯")
    asian=classify_competition("亚洲杯")
    assert wc["tier1"]==euro["tier1"]==asian["tier1"]=="NATIONAL_TEAM_MAJOR"
    assert wc["sport_scope"]=="national_team"
    assert wc["model_key"]!=euro["model_key"]!=asian["model_key"]


def test_qualifiers_and_friendlies_are_separate():
    qual=classify_competition("世界杯预选赛")
    friendly=classify_competition("国际友谊赛")
    assert qual["tier1"]=="NATIONAL_TEAM_QUALIFIER"
    assert friendly["tier1"]=="NATIONAL_TEAM_FRIENDLY"
    assert model_route(qual)["status"]=="ROUTED"


def test_unknown_competition_is_held_not_guessed():
    unknown=classify_competition("Some Regional Invitational Cup")
    route=model_route(unknown)
    assert unknown["classification_status"]=="UNRESOLVED"
    assert route["status"]=="HOLD"
    assert route["model_key"]=="NO_MODEL"


def test_official_code_overrides_free_text():
    result=classify_competition("some translated label",competition_code="UEFA_UEL")
    assert result["competition_id"]=="UEFA_UEL"
    assert result["classification_status"]=="VERIFIED_CODE"



def test_ambiguous_generic_competition_names_are_not_guessed():
    for label in ("Premier League","Champions League","FA Cup","Serie A","Bundesliga"):
        result=classify_competition(label)
        assert result["classification_status"]=="UNRESOLVED"
        assert model_route(result)["status"]=="HOLD"
