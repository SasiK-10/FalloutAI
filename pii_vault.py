import uuid
import re
from typing import Any, Dict

from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern

_VAULT: Dict[str, Dict[str, str]] = {}

print("Loading Presidio NLP model...")
analyzer = AnalyzerEngine()

# Presidio's default NLP model reliably tags cities/states as LOCATION but
# misses street addresses ("105 Decker Ct") because they look like generic
# number+word sequences. Inject a regex recognizer so street addresses get
# masked as [STREET_ADDRESS_xxxx] before any text reaches the LLM. The
# trailing optional group absorbs apartment/unit designators so "Apt 4B"
# is captured as part of the same address token rather than leaking.
_address_regex = (
    r"\b\d+\s+[a-zA-Z0-9\s]+"
    r"(?:St|Street|Rd|Road|Ave|Avenue|Blvd|Boulevard|Dr|Drive|"
    r"Ln|Lane|Ct|Court|Pl|Place|Sq|Square|Trl|Trail|Pkwy|Parkway|Cir|Circle|"
    r"Loop|Way|Hwy|Highway|Ter|Terrace|Xing|Crossing|Expy|Expressway|"
    r"Run|Row|Walk|Aly|Alley|Path|Ridge|Bnd|Bend|Hollow|Holw)"
    r"(?:\s*,?\s*(?:Apt|Ste|Suite|Unit|#)\s*[A-Za-z0-9-]+)?\b"
)
# Score 0.95 beats Presidio's default PER score so the STREET_ADDRESS span
# wins when Presidio's NER speculatively tags "7330 Parkridge Blvd" as a
# person name over the same character range.
_address_pattern = Pattern(name="street_address", regex=_address_regex, score=0.95)
_address_recognizer = PatternRecognizer(
    supported_entity="STREET_ADDRESS", patterns=[_address_pattern]
)
analyzer.registry.add_recognizer(_address_recognizer)

# Presidio's default US_SSN recognizer requires strong context words and
# often scores below the analyze() threshold even when the SSN shape is
# unambiguous. Add a high-confidence regex so SSN-shaped strings are always
# caught regardless of surrounding text.
_ssn_pattern = Pattern(
    name="us_ssn_strict", regex=r"\b\d{3}-\d{2}-\d{4}\b", score=0.9
)
_ssn_recognizer = PatternRecognizer(
    supported_entity="US_SSN", patterns=[_ssn_pattern]
)
analyzer.registry.add_recognizer(_ssn_recognizer)

# Presidio's NLP LOCATION detection is context-dependent — it catches "TX"
# after "Dallas," but not always after "Irving TX." Add a hard regex for
# the 50 state codes + DC so abbreviations are deterministic — but ONLY
# when preceded by a comma. This rules out uppercase-conjunction false
# positives like "fiber OR copper" (Oregon) or "DNS IN bind" (Indiana)
# while still catching the common "City, ST" and "Address, City, ST" forms.
# Fixed-width lookbehind (re requires fixed width) covers "," and ", ".
_us_state_abbrev_regex = (
    r"(?:(?<=,\s)|(?<=,))"
    r"(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|"
    r"MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|"
    r"TN|TX|UT|VT|VA|WA|WV|WI|WY|DC)\b"
)
_state_abbrev_pattern = Pattern(
    name="us_state_abbrev", regex=_us_state_abbrev_regex, score=0.7
)

# Full state names don't collide with English conjunctions, so they don't
# need a comma lookbehind. Case-sensitive so "texas" in "texas hold'em"
# or lowercase noise won't trigger. Score 0.85 lets it beat Presidio's
# default PER score when a span like "Texas" could go either way.
# Washington/Georgia/Virginia are split out into a separate pattern
# because they're common person names — see below.
_us_state_fullname_regex = (
    r"\b(?:Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|"
    r"Delaware|Florida|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|"
    r"Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|"
    r"Mississippi|Missouri|Montana|Nebraska|Nevada|"
    r"New\s+Hampshire|New\s+Jersey|New\s+Mexico|New\s+York|"
    r"North\s+Carolina|North\s+Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|"
    r"Rhode\s+Island|South\s+Carolina|South\s+Dakota|Tennessee|Texas|Utah|"
    r"Vermont|West\s+Virginia|Wisconsin|Wyoming|"
    r"District\s+of\s+Columbia)\b"
)
_state_fullname_pattern = Pattern(
    name="us_state_fullname", regex=_us_state_fullname_regex, score=0.85
)

# Washington / Georgia / Virginia double as common first- or last-names.
# Keep them detectable as a safety net (score 0.6 still passes Presidio's
# 0.35 default threshold) but drop the score below Presidio's default PER
# (~0.85). When the NER tags "Washington called..." as PERSON, the
# higher-scored PER span wins the overlap tiebreaker; when NER misses,
# this fallback still masks — we lose the category distinction but
# never leak.
_us_state_fullname_ambiguous_regex = r"\b(?:Washington|Georgia|Virginia)\b"
_state_fullname_ambiguous_pattern = Pattern(
    name="us_state_fullname_ambiguous",
    regex=_us_state_fullname_ambiguous_regex,
    score=0.6,
)

# "City ST" without the "," — Irving TX, Dallas TX, Plano TX. The
# comma-before state_abbrev_pattern misses these; we need a separate
# rule that's still tight enough to reject "fiber OR copper" (OR),
# "DNS IN bind" (IN), and "The TX budget is..." (TX).
#   - [A-Z][a-z]{3,}\s+ → preceding word must be Title-case and 4+ chars.
#     Filters out all-caps tech jargon (DNS, CRM, ISO) and short English
#     words (The, To, On) that are title-case at sentence start.
#   - Trailing ZIP is OPTIONAL and absorbed into the span when present.
#     "Irving TX 75063" masks as one LOCATION block; "Irving TX." still
#     matches as "Irving TX" with the period outside the span.
#   - When no ZIP/punctuation follows, we still require the state code to
#     be at a word boundary — done implicitly by the state alternation's
#     trailing \b — so "This TX budget" (TX followed by word chars) never
#     matches; "budget" has no leading digit/punct so the optional ZIP
#     group doesn't engage and the plain \b anchor rejects the follow-on.
# Masks the whole "City ST [ZIP]" span as a single LOCATION so the city
# gets masked alongside the state even when Presidio NER misses it.
_city_state_abbrev_regex = (
    r"\b[A-Z][a-z]{3,}\s+"
    r"(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|"
    r"MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|"
    r"TN|TX|UT|VT|VA|WA|WV|WI|WY|DC)\b"
    r"(?:[,\s.]+\d{5}(?:-\d{4})?)?"
)
_city_state_abbrev_pattern = Pattern(
    name="city_state_abbrev", regex=_city_state_abbrev_regex, score=0.8
)

# ZIP after a spelled-out state name — "Irving, Texas 75062" or
# "Albany, New York 12207". Match the whole "FullState ZIP" span as a
# single LOCATION. The standalone state_fullname_pattern still matches
# the state alone, but overlap resolution keeps the longer span
# (state + ZIP) so the ZIP gets masked.
# Separator is [,\s.]+ so every mix of commas, whitespace (including
# newlines), and trailing periods between the state and ZIP is caught:
# "Texas, 75062", "Texas 75062", "texas ,75062", "TEXAS\n75062",
# "Texas. 75062". Case-insensitive because the required ZIP anchor rules
# out false positives like "texas hold'em" — a bare "texas" with no
# 5-digit follower never matches this pattern.
_fullstate_zip_regex = (
    r"(?i)\b(?:Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|"
    r"Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|"
    r"Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|"
    r"Mississippi|Missouri|Montana|Nebraska|Nevada|"
    r"New\s+Hampshire|New\s+Jersey|New\s+Mexico|New\s+York|"
    r"North\s+Carolina|North\s+Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|"
    r"Rhode\s+Island|South\s+Carolina|South\s+Dakota|Tennessee|Texas|Utah|"
    r"Vermont|Virginia|Washington|West\s+Virginia|Wisconsin|Wyoming|"
    r"District\s+of\s+Columbia)"
    r"[,\s.]+\d{5}(?:-\d{4})?\b"
)
_fullstate_zip_pattern = Pattern(
    name="fullstate_zip", regex=_fullstate_zip_regex, score=0.9
)

_state_recognizer = PatternRecognizer(
    supported_entity="LOCATION",
    patterns=[
        _state_abbrev_pattern,
        _state_fullname_pattern,
        _state_fullname_ambiguous_pattern,
        _city_state_abbrev_pattern,
        _fullstate_zip_pattern,
    ],
)
analyzer.registry.add_recognizer(_state_recognizer)

# Washington / Georgia / Virginia as PERSON names. Presidio's spaCy NER
# reliably tags these as GPE (location) even in clearly person-like
# contexts ("Washington called about the order"), so the default NER
# alone gets the category wrong. We flip it back to PERSON by pattern-
# matching the name + a lookahead for person-only context: possessive
# "'s" or an action verb that only people do (called, submitted,
# emailed, signed, quit, etc.). Score 0.9 beats Presidio's GPE score of
# 0.85 so the PERSON span wins overlap resolution on the same token.
# Deliberately excludes ambiguous verbs like "is/was/has" that fit both
# persons and places ("Washington is a state" vs. "Washington is tall")
# — category stays LOCATION in those cases, which is the right default
# for a state-name token with no person signal.
# Pattern A — name followed by possessive "'s" or a person-action verb.
# "Washington called about the order.", "Georgia's phone number...".
_ambiguous_person_trailing_regex = (
    r"\b(?:Washington|Georgia|Virginia)\b"
    r"(?="
    r"'s\b"
    r"|\s+(?:called|submitted|emailed|phoned|sent|wrote|signed|joined|"
    r"quit|hired|fired|met|replied|responded|contacted|agreed|asked|"
    r"told|said|mentioned|reported|requested|noted|works|lives|owns|"
    r"manages|runs|leads|heads|gave|got|took|came|went|picked|chose|"
    r"prefers|loves|hates|typed|spoke|talked|visited|arrived|drove|"
    r"flew|walked|confirmed|denied|accepted|rejected|approved|"
    r"purchased|ordered|canceled|cancelled|paid|owed|earned|spent)\b"
    r")"
)
_ambiguous_person_trailing_pattern = Pattern(
    name="ambiguous_person_trailing",
    regex=_ambiguous_person_trailing_regex,
    score=0.9,
)

# Pattern B — name preceded by a "name introduction" phrase:
#   "my name is Washington", "I'm Georgia", "this is Virginia", "call me Washington".
# Python's re requires fixed-width lookbehinds, so each introduction
# phrase is its own Pattern entry. Each lookbehind alternation branch
# has equal width ([mM] / [iI] / [tT] / [cC] is 1 char either way).
_ambiguous_person_intro_my_name_regex = (
    r"(?<=[mM]y name is\s)\b(?:Washington|Georgia|Virginia)\b"
)
_ambiguous_person_intro_im_regex = (
    r"(?<=[iI]'m\s)\b(?:Washington|Georgia|Virginia)\b"
)
_ambiguous_person_intro_i_am_regex = (
    r"(?<=[iI] am\s)\b(?:Washington|Georgia|Virginia)\b"
)
_ambiguous_person_intro_this_is_regex = (
    r"(?<=[tT]his is\s)\b(?:Washington|Georgia|Virginia)\b"
)
_ambiguous_person_intro_call_me_regex = (
    r"(?<=[cC]all me\s)\b(?:Washington|Georgia|Virginia)\b"
)

_ambiguous_person_intro_patterns = [
    Pattern(
        name="ambiguous_person_intro_my_name",
        regex=_ambiguous_person_intro_my_name_regex,
        score=0.9,
    ),
    Pattern(
        name="ambiguous_person_intro_im",
        regex=_ambiguous_person_intro_im_regex,
        score=0.9,
    ),
    Pattern(
        name="ambiguous_person_intro_i_am",
        regex=_ambiguous_person_intro_i_am_regex,
        score=0.9,
    ),
    Pattern(
        name="ambiguous_person_intro_this_is",
        regex=_ambiguous_person_intro_this_is_regex,
        score=0.9,
    ),
    Pattern(
        name="ambiguous_person_intro_call_me",
        regex=_ambiguous_person_intro_call_me_regex,
        score=0.9,
    ),
]

_ambiguous_person_recognizer = PatternRecognizer(
    supported_entity="PERSON",
    patterns=[_ambiguous_person_trailing_pattern, *_ambiguous_person_intro_patterns],
)
analyzer.registry.add_recognizer(_ambiguous_person_recognizer)

# ZIP codes are bare 5-digit numbers — without context they'd false-positive
# on product SKUs, order IDs, and speed tiers. Gate on a 2-letter state
# code + a separator. An earlier design used three fixed-width lookbehind
# patterns (one per separator variant), which missed "MD , 21201" and
# any newline/double-space/period separators. Forward-matching the whole
# "<state><sep><zip>" span as a single block sidesteps the fixed-width
# lookbehind constraint and covers every separator mix in one pattern:
#   "TX 75062", "TX,75062", "TX, 75062", "TX ,75062", "TX , 75062",
#   "TX\n75062", "TX  75062", "TX.75062", "TX. 75062".
# Case-insensitive via (?i) so "Tx 75062", "tx 75062", "TX 75062" all
# match the same way — users don't reliably uppercase state codes. The
# 5-digit ZIP anchor keeps false-positive rate low even on collisions
# with English words ("in 12345", "or 12345", "id 12345") because a bare
# word followed by exactly 5 digits is rare in CPQ chat text. NOT
# extended to _us_state_abbrev_regex or _city_state_abbrev_regex — those
# lack the ZIP anchor and would over-mask conjunctions like "apples, or
# bananas" or short sentence-starts like "Charlie In" if case-insensitive.
# ZIPs after spelled-out state names ("Texas 75062") are handled by
# _fullstate_zip_pattern above; same block-match strategy, case-insensitive.
_STATE_ABBREV_ALT = (
    r"(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|"
    r"MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|"
    r"TN|TX|UT|VT|VA|WA|WV|WI|WY|DC)"
)
_state_abbrev_zip_pattern = Pattern(
    name="us_state_abbrev_zip_block",
    regex=rf"(?i)\b{_STATE_ABBREV_ALT}[,\s.]+\d{{5}}(?:-\d{{4}})?\b",
    score=0.8,
)
_zip_recognizer = PatternRecognizer(
    supported_entity="US_ZIP_CODE",
    patterns=[_state_abbrev_zip_pattern],
)
analyzer.registry.add_recognizer(_zip_recognizer)

print("Presidio ready with custom Address / SSN / State / ZIP recognizers.")

# Restrict masking to the entities the CPQ flow actually collects. Presidio's
# default recognizer set (DATE_TIME, CREDIT_CARD, URL, IP_ADDRESS, IBAN, etc.)
# fires opportunistically on tool JSON and can corrupt delimiters when a span
# crosses structural characters — scoping the analyzer eliminates that risk
# and keeps masking focused on name / email / phone / full address.
_ALLOWED_ENTITIES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "STREET_ADDRESS",
    "LOCATION",
    "US_ZIP_CODE",
]

def _generate_token(entity_type: str) -> str:
    short_hash = uuid.uuid4().hex[:4].upper()
    return f"[{entity_type}_{short_hash}]"

# =============================================================================
# INGRESS: Masking PII (Human -> LLM)
# =============================================================================
def mask_pii(thread_id: str, data: Any) -> Any:
    """Mask PII in a string, or recursively in every string leaf of a
    dict/list. Non-string leaves (bool, int, None) pass through unchanged.

    The structural walk is what keeps tool JSON safe: Presidio analyzes a
    character stream and cannot tell structural delimiters from content,
    so running it over a serialized JSON blob risks a recognizer eating
    spans that straddle quotes/colons/commas and corrupting the payload.
    Walking the parsed structure and masking only string leaves closes
    that whole class of bug.
    """
    if isinstance(data, dict):
        return {k: mask_pii(thread_id, v) for k, v in data.items()}
    if isinstance(data, list):
        return [mask_pii(thread_id, item) for item in data]
    if not isinstance(data, str) or not data.strip():
        return data

    text = data

    if thread_id not in _VAULT:
        _VAULT[thread_id] = {}

    vault = _VAULT[thread_id]

    results = analyzer.analyze(text=text, entities=_ALLOWED_ENTITIES, language='en')

    # --- FIX: Resolve Overlapping Entities ---
    # Sort by length descending (full emails/names over fragments), with
    # score as the tiebreaker. The score tiebreaker matters when two
    # recognizers produce the same span with different entity types —
    # e.g., Presidio's PER vs. our LOCATION fallback on "Washington".
    # Higher score wins, so the well-categorized result survives.
    results.sort(key=lambda x: (x.end - x.start, x.score), reverse=True)

    filtered_results = []
    for res in results:
        overlap = False
        for f_res in filtered_results:
            # Check if this entity overlaps with one we already kept
            if max(res.start, f_res.start) < min(res.end, f_res.end):
                overlap = True
                break
        if not overlap:
            filtered_results.append(res)

    # Sort the clean list backwards for safe string splicing
    filtered_results.sort(key=lambda x: x.start, reverse=True)

    masked_text = text
    for result in filtered_results:
        raw_value = text[result.start:result.end]
        # Reuse an existing token for the same raw value so downstream
        # equality checks (e.g. inputs.validated_address == state.validated_address
        # in nodes/tools.py) remain stable across turns.
        existing_token = next(
            (t for t, raw in vault.items() if raw == raw_value), None
        )
        if existing_token is not None:
            token = existing_token
        else:
            token = _generate_token(result.entity_type)
            vault[token] = raw_value
        masked_text = masked_text[:result.start] + token + masked_text[result.end:]

    # Vault-backed fallback sweep. Presidio's spaCy NER misses non-Western
    # names (e.g. "Sasikanth Bhairavabhatla" tags as LOCATION below the
    # confidence threshold) and names embedded in JSON-style punctuation.
    # After Presidio's pass, scan for any raw vault values already tokenized
    # on a prior turn and swap in the existing token. Only catches repeat
    # occurrences — first-occurrence misses still depend on Presidio.
    # Longest-first ordering prevents a shorter entry (e.g. "John") from
    # eating a substring of a longer one (e.g. "John Doe").
    for token, raw_value in sorted(
        vault.items(), key=lambda kv: len(kv[1]), reverse=True
    ):
        if raw_value and raw_value in masked_text:
            pattern = re.compile(r"\b" + re.escape(raw_value) + r"\b")
            masked_text = pattern.sub(token, masked_text)

    return masked_text

# =============================================================================
# EGRESS: Unmasking PII (LLM -> Tools)
# =============================================================================
def unmask_pii(thread_id: str, data: Any) -> Any:
    if thread_id not in _VAULT:
        return data

    vault = _VAULT[thread_id]

    if isinstance(data, str):
        unmasked_text = data
        for token, raw_value in vault.items():
            unmasked_text = unmasked_text.replace(token, raw_value)
        return unmasked_text

    if isinstance(data, dict):
        return {k: unmask_pii(thread_id, v) for k, v in data.items()}

    if isinstance(data, list):
        return [unmask_pii(thread_id, item) for item in data]

    return data

# =============================================================================
# QUICK TEST HARNESS
# =============================================================================
if __name__ == "__main__":
    test_thread = "thread_xyz123"
    
    print("\n--- 1. INGRESS (User sends message) ---")
    user_input = "Hey, my name is Washington , my email is kumar.doe@gmail.com and my number is 555-867-5309. I live in 105 Decker Ct,Irving , Texas."
    print(f"Raw Input:    {user_input}")
    
    masked_input = mask_pii(test_thread, user_input)
    print(f"\nMasked Input: {masked_input}")
    print(f"\nCurrent Vault State:\n{_VAULT}")
    
    print("\n--- 2. EGRESS (Dispatcher unmasks for actual tool) ---")
    # Dynamically extract the generated tokens from the masked text for the test
    import re
    tokens = re.findall(r'\[.*?\]', masked_input)
    
    # Map them to what the LLM *would* output in a JSON tool call.
    # The input has two LOCATION hits ("Irving", "Texas") — collect both so
    # the egress test demonstrates list-of-tokens unmasking too.
    llm_tool_call_args = {
        "contact_name": next((t for t in tokens if "PERSON" in t), ""),
        "contact_email": next((t for t in tokens if "EMAIL" in t), ""),
        "contact_phone": next((t for t in tokens if "PHONE" in t), ""),
        "street_address": next((t for t in tokens if "STREET_ADDRESS" in t), ""),
        "locations": [t for t in tokens if "LOCATION" in t],
    }
    
    print(f"LLM Generates Tool Args: {llm_tool_call_args}")
    
    real_tool_args = unmask_pii(test_thread, llm_tool_call_args)
    print(f"\nArgs passed to backend tool: {real_tool_args}")