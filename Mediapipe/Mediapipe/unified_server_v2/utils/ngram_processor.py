#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
N-gram Based Vietnamese Text Processor
Tách từ và thêm dấu cho văn bản tiếng Việt sử dụng N-gram model
"""
import pickle
import os
from typing import List, Tuple, Optional
from functools import lru_cache

# Global variables for loaded models
ngram_model = None
vn_cand_map = None
vn_syllables_set = None
vn_syllables_no_accent_set = None
NGRAM_MODEL_LOADED = False

# Cache controls (model-related only)
DEFAULT_BEAM_WIDTH = int(os.environ.get("TRIGRAM_BEAM_WIDTH", "3"))
MAX_CANDS_PER_SYLLABLE = int(os.environ.get("NGRAM_MAX_CANDS_PER_SYLLABLE", "0"))  # 0 = no cap


def _safe_load_pickle_if_fresh(pkl_path: str, src_path: str):
    try:
        if os.path.isfile(pkl_path) and os.path.isfile(src_path):
            if os.path.getmtime(pkl_path) >= os.path.getmtime(src_path):
                with open(pkl_path, "rb") as f:
                    return pickle.load(f)
    except Exception:
        pass
    return None


def _safe_dump_pickle(obj, pkl_path: str):
    try:
        with open(pkl_path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass


def load_ngram_models():
    """Load N-gram model, candidate map và syllables"""
    global ngram_model, vn_cand_map, vn_syllables_set, vn_syllables_no_accent_set, NGRAM_MODEL_LOADED

    try:
        # Model files are in utils/Ngram_model/
        base_dir = os.path.join(os.path.dirname(__file__), 'Ngram_model')

        # Load N-gram model
        ngram_model_path = os.path.join(base_dir, 'ngram_model.pkl')
        print(f"Loading N-gram model from {ngram_model_path}...")
        with open(ngram_model_path, 'rb') as f:
            ngram_model = pickle.load(f)
        print("[OK] N-gram model loaded")

        # Load Vietnamese syllables
        syllables_path = os.path.join(base_dir, 'vn_syllables.txt')
        print(f"Loading Vietnamese syllables from {syllables_path}...")

        # Disk cache for candidate map and no-accent syllable set (rebuilt only when txt changes)
        cand_cache_path = os.path.join(base_dir, "vn_cand_map.pkl")
        noaccent_cache_path = os.path.join(base_dir, "vn_syllables_no_accent_set.pkl")

        cached_cand_map = _safe_load_pickle_if_fresh(cand_cache_path, syllables_path)
        cached_noaccent_set = _safe_load_pickle_if_fresh(noaccent_cache_path, syllables_path)

        if cached_cand_map is not None and cached_noaccent_set is not None:
            vn_cand_map = cached_cand_map
            vn_syllables_no_accent_set = cached_noaccent_set
            with open(syllables_path, 'r', encoding='utf-8') as f:
                vn_syllables_set = set(line.strip().lower() for line in f if line.strip())
        else:
            with open(syllables_path, 'r', encoding='utf-8') as f:
                vn_syllables_set = set()
                vn_syllables_no_accent_set = set()
                vn_cand_map = {}

                for line in f:
                    w = line.strip().lower()
                    if not w:
                        continue
                    vn_syllables_set.add(w)
                    k = remove_vietnamese_accents(w)
                    vn_syllables_no_accent_set.add(k)
                    vn_cand_map.setdefault(k, set()).add(w)

            # Normalize cand map to lists (stable ordering)
            vn_cand_map = {k: sorted(list(v)) for k, v in vn_cand_map.items()}

            _safe_dump_pickle(vn_cand_map, cand_cache_path)
            _safe_dump_pickle(vn_syllables_no_accent_set, noaccent_cache_path)

        print(f"[OK] Vietnamese syllables loaded ({len(vn_syllables_set)} syllables)")

        NGRAM_MODEL_LOADED = True
        print("[OK] All N-gram models loaded successfully")

    except Exception as e:
        NGRAM_MODEL_LOADED = False
        print(f"[WARNING] Error loading N-gram models: {e}")
        import traceback
        traceback.print_exc()


def remove_vietnamese_accents(text: str) -> str:
    """
    Loại bỏ dấu tiếng Việt
    """
    accent_map = {
        'à': 'a', 'á': 'a', 'ả': 'a', 'ã': 'a', 'ạ': 'a',
        'ă': 'a', 'ằ': 'a', 'ắ': 'a', 'ẳ': 'a', 'ẵ': 'a', 'ặ': 'a',
        'â': 'a', 'ầ': 'a', 'ấ': 'a', 'ẩ': 'a', 'ẫ': 'a', 'ậ': 'a',
        'è': 'e', 'é': 'e', 'ẻ': 'e', 'ẽ': 'e', 'ẹ': 'e',
        'ê': 'e', 'ề': 'e', 'ế': 'e', 'ể': 'e', 'ễ': 'e', 'ệ': 'e',
        'ì': 'i', 'í': 'i', 'ỉ': 'i', 'ĩ': 'i', 'ị': 'i',
        'ò': 'o', 'ó': 'o', 'ỏ': 'o', 'õ': 'o', 'ọ': 'o',
        'ô': 'o', 'ồ': 'o', 'ố': 'o', 'ổ': 'o', 'ỗ': 'o', 'ộ': 'o',
        'ơ': 'o', 'ờ': 'o', 'ớ': 'o', 'ở': 'o', 'ỡ': 'o', 'ợ': 'o',
        'ù': 'u', 'ú': 'u', 'ủ': 'u', 'ũ': 'u', 'ụ': 'u',
        'ư': 'u', 'ừ': 'u', 'ứ': 'u', 'ử': 'u', 'ữ': 'u', 'ự': 'u',
        'ỳ': 'y', 'ý': 'y', 'ỷ': 'y', 'ỹ': 'y', 'ỵ': 'y',
        'đ': 'd',
        'À': 'A', 'Á': 'A', 'Ả': 'A', 'Ã': 'A', 'Ạ': 'A',
        'Ă': 'A', 'Ằ': 'A', 'Ắ': 'A', 'Ẳ': 'A', 'Ẵ': 'A', 'Ặ': 'A',
        'Â': 'A', 'Ầ': 'A', 'Ấ': 'A', 'Ẩ': 'A', 'Ẫ': 'A', 'Ậ': 'A',
        'È': 'E', 'É': 'E', 'Ẻ': 'E', 'Ẽ': 'E', 'Ẹ': 'E',
        'Ê': 'E', 'Ề': 'E', 'Ế': 'E', 'Ể': 'E', 'Ễ': 'E', 'Ệ': 'E',
        'Ì': 'I', 'Í': 'I', 'Ỉ': 'I', 'Ĩ': 'I', 'Ị': 'I',
        'Ò': 'O', 'Ó': 'O', 'Ỏ': 'O', 'Õ': 'O', 'Ọ': 'O',
        'Ô': 'O', 'Ồ': 'O', 'Ố': 'O', 'Ổ': 'O', 'Ỗ': 'O', 'Ộ': 'O',
        'Ơ': 'O', 'Ờ': 'O', 'Ớ': 'O', 'Ở': 'O', 'Ỡ': 'O', 'Ợ': 'O',
        'Ù': 'U', 'Ú': 'U', 'Ủ': 'U', 'Ũ': 'U', 'Ụ': 'U',
        'Ư': 'U', 'Ừ': 'U', 'Ứ': 'U', 'Ử': 'U', 'Ữ': 'U', 'Ự': 'U',
        'Ỳ': 'Y', 'Ý': 'Y', 'Ỷ': 'Y', 'Ỹ': 'Y', 'Ỵ': 'Y',
        'Đ': 'D',
    }

    result = []
    for char in text:
        result.append(accent_map.get(char, char))
    return ''.join(result)


def segment_text_with_syllables(text: str) -> List[str]:
    """
    Tách text thành các syllables sử dụng dynamic programming
    với danh sách syllables từ vn_syllables.txt
    OPTIMIZED: Giảm window size để nhanh hơn
    """
    if not NGRAM_MODEL_LOADED or vn_syllables_set is None:
        # Fallback: tách theo space
        return text.split()

    text = text.lower().strip()
    if not text:
        return []

    # Convert text thành không dấu để so sánh với syllables
    text_no_accent = remove_vietnamese_accents(text)
    n = len(text_no_accent)

    # Dynamic programming
    dp = [None] * (n + 1)
    dp[0] = []

    # Use no-accent syllable set for matching
    local_noaccent_set = vn_syllables_no_accent_set if vn_syllables_no_accent_set is not None else set()

    for i in range(1, n + 1):
        for j in range(max(0, i - 20), i):
            syllable = text_no_accent[j:i]

            if syllable in local_noaccent_set and dp[j] is not None:
                if dp[i] is None or len(dp[j]) + 1 < len(dp[i]):
                    # Keep original slice from `text` (preserves original spacing/characters if any)
                    dp[i] = dp[j] + [text[j:i]]

    # Nếu không tách được, fallback
    if dp[n] is None:
        # Thử tách theo space nếu có
        if ' ' in text:
            return text.split()
        # Hoặc trả về từng ký tự
        return list(text)

    return dp[n]


@lru_cache(maxsize=8192)
def _candidates_cached(syllable_no_accent: str) -> Tuple[str, ...]:
    if not NGRAM_MODEL_LOADED or vn_cand_map is None:
        return (syllable_no_accent,)

    s = syllable_no_accent.lower()

    if s in vn_cand_map:
        cands = vn_cand_map[s]
        if isinstance(cands, list):
            out = tuple(cands)
        else:
            out = (str(cands),)
    else:
        # If not in map, keep as-is
        out = (s,)

    # Optional cap (for latency control)
    if MAX_CANDS_PER_SYLLABLE and len(out) > MAX_CANDS_PER_SYLLABLE:
        out = out[:MAX_CANDS_PER_SYLLABLE]

    return out if out else (s,)


def get_candidates_for_syllable(syllable_no_accent: str) -> List[str]:
    """
    Lấy danh sách candidates có dấu cho một syllable không dấu
    """
    return list(_candidates_cached((syllable_no_accent or "").lower()))


@lru_cache(maxsize=500000)  # Tăng cache size để tránh cache miss
def _lm_logscore(next_token: str, h1: str, h2: str) -> float:
    if not NGRAM_MODEL_LOADED or ngram_model is None:
        return 0.0
    try:
        hist: List[str] = []
        if h1:
            hist.append(h1)
        if h2:
            hist.append(h2)
        if hasattr(ngram_model, "logscore"):
            return float(ngram_model.logscore(next_token, hist))
        # If only `score` exists, convert to log domain safely
        if hasattr(ngram_model, "score"):
            p = float(ngram_model.score(next_token, hist))
            if p <= 0.0:
                return -1e9
            # natural log
            import math
            return float(math.log(p))
        return 0.0
    except Exception:
        return -1e9


def score_sequence_with_ngram(sequence: List[str]) -> float:
    """
    Tính score của một sequence sử dụng N-gram model
    """
    if not NGRAM_MODEL_LOADED or ngram_model is None:
        return 0.0

    try:
        # Use incremental LM scoring: sum logscore(token_i | history)
        total = 0.0
        seq = [s.lower() for s in sequence if s]
        for i, tok in enumerate(seq):
            if i == 0:
                h1, h2 = "", ""
            elif i == 1:
                h1, h2 = seq[i - 1], ""
            else:
                h1, h2 = seq[i - 2], seq[i - 1]
            total += _lm_logscore(tok, h1, h2)
        return total
    except Exception:
        return 0.0


def find_best_sequence_with_beam_search(
    syllables_no_accent: List[str],
    beam_width: int = 3
    
) -> List[str]:
    """
    Tìm sequence tốt nhất sử dụng beam search với N-gram model
    """
    if not syllables_no_accent:
        return []

    if not NGRAM_MODEL_LOADED:
        # Fallback: trả về syllables gốc
        return syllables_no_accent

    bw = int(beam_width) if beam_width and beam_width > 0 else 1
    if bw <= 1:
        # Greedy decoding (compatible fallback)
        seq: List[str] = []
        for s_no in syllables_no_accent:
            cands = get_candidates_for_syllable(s_no)
            if not seq:
                h1, h2 = "", ""
            elif len(seq) == 1:
                h1, h2 = seq[-1], ""
            else:
                h1, h2 = seq[-2], seq[-1]
            best = max(cands, key=lambda c: _lm_logscore(c, h1, h2))
            seq.append(best)
        return seq

    # Beam: list of (sequence, cumulative_score)
    beam: List[Tuple[List[str], float]] = [([], 0.0)]

    for s_no in syllables_no_accent:
        candidates = get_candidates_for_syllable(s_no)
        new_beam: List[Tuple[List[str], float]] = []

        for seq, score in beam:
            if len(seq) >= 2:
                h1, h2 = seq[-2], seq[-1]
            elif len(seq) == 1:
                h1, h2 = seq[-1], ""
            else:
                h1, h2 = "", ""

            for cand in candidates:
                s = score + _lm_logscore(cand, h1, h2)
                new_beam.append((seq + [cand], s))

        new_beam.sort(key=lambda x: x[1], reverse=True)
        beam = new_beam[:bw] if new_beam else beam

    return beam[0][0] if beam else syllables_no_accent


def process_text_with_ngram(text: str) -> str:
    """
    Xử lý text: tách từ và thêm dấu sử dụng N-gram model

    Args:
        text: Text không dấu hoặc có dấu (sẽ được chuẩn hóa)

    Returns:
        Text đã được thêm dấu
    """
    if not text or not text.strip():
        return text

    if not NGRAM_MODEL_LOADED:
        print("[WARNING] N-gram model not loaded, returning original text")
        return text

    try:
        import time
        start_time = time.time()
        
        # Bước 1: Loại bỏ dấu nếu có (chuẩn hóa input)
        text_no_accent = remove_vietnamese_accents(text.lower().strip())
        print(f"[Ngram] Processing: '{text_no_accent}'")

        # Bước 2: Tách thành syllables
        t1 = time.time()
        syllables_no_accent = segment_text_with_syllables(text_no_accent)
        print(f"[Ngram] Segmentation: {time.time() - t1:.2f}s -> {syllables_no_accent}")

        if not syllables_no_accent:
            return text

        # Bước 3: Tìm sequence tốt nhất với N-gram
        t2 = time.time()
        best_sequence = find_best_sequence_with_beam_search(syllables_no_accent, beam_width=DEFAULT_BEAM_WIDTH)
        print(f"[Ngram] Beam search: {time.time() - t2:.2f}s")

        # Bước 4: Ghép thành câu
        result = ' '.join(best_sequence)

        # Bước 5: Viết hoa chữ cái đầu và thêm dấu câu
        if result:
            result = result[0].upper() + result[1:]
            if result[-1] not in '.?!':
                result += '.'

        total_time = time.time() - start_time
        try:
            print(f"[Ngram] Total: {total_time:.2f}s -> '{result}'")
        except UnicodeEncodeError:
            print(f"[Ngram] Total: {total_time:.2f}s (output contains Vietnamese chars)")
        
        return result

    except Exception as e:
        print(f"Error in process_text_with_ngram: {e}")
        import traceback
        traceback.print_exc()
        return text


# Load models khi import module
print("Initializing N-gram processor...")
load_ngram_models()
