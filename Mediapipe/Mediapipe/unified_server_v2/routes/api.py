#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API routes for Raspberry Pi client
Authentication: API Key in header X-API-Key
"""
from flask import Blueprint, request, jsonify
from functools import wraps
from database.models import db, User, ConversationHistory
from datetime import datetime
import sys
import os

# Add parent directory to import accent model utils
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

api_bp = Blueprint('api', __name__, url_prefix='/api')


# Vietnamese accent processing (from original server)
try:
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    
    model_path = "peterhung/vietnamese-accent-marker-xlm-roberta"
    accent_tokenizer = AutoTokenizer.from_pretrained(model_path, add_prefix_space=True)
    accent_model = AutoModelForTokenClassification.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    accent_model.to(device)
    accent_model.eval()
    
    # Load label list
    label_list = []
    try:
        with open("./selected_tags_names.txt", "r", encoding="utf-8") as f:
            label_list = [line.strip() for line in f if line.strip()]
    except:
        pass
    
    TOKENIZER_WORD_PREFIX = "▁"
    ACCENT_MODEL_LOADED = True
    print("✓ Accent model loaded for API")
    
except Exception as e:
    ACCENT_MODEL_LOADED = False
    print(f"⚠ Accent model not loaded for API: {e}")


# Vietnamese dictionary for word segmentation
VIETNAMESE_DICT = {
    'chao', 'cac', 'ban', 'toi', 'la', 'ten', 'gi', 'cam', 'on', 'khong', 'vang',
    'da', 'duoc', 'roi', 'oi', 'a', 'u', 'xin', 'chi', 'minh', 'chung',
    'may', 'no', 'ho', 'nguoi', 'ong', 'ba', 'chu', 'bac', 'co', 'di',
    'bo', 'me', 'gai', 'noi', 'ngoai', 'chau', 'bau', 'vo', 'chong', 'dinh',
    'tre', 'gia', 'lon', 'nho', 'be', 'thap', 'gay', 'map', 'dep', 'xau', 'tot',
    'den', 've', 'len', 'xuong', 'vao', 'lam', 'an', 'uong', 'ngu',
    'thuc', 'day', 'nhin', 'doc', 'viet', 'noi', 'hoi', 'tra', 'loi',
    'hoc', 'choi', 'biet', 'hieu', 'yeu', 'thuong', 'ghet', 'thich', 'muon',
    'can', 'phai', 'nen', 'dung', 'ngoi', 'nam', 'chay', 'nhay',
    'mo', 'dong', 'bat', 'tat', 'mua', 'ban', 'gui', 'nhan', 'goi', 'tim', 'kiem',
    'rat', 'qua', 'hoi', 'kha', 'tuong', 'doi', 'nua', 'cung', 'dang', 'se',
    'mot', 'hai', 'ba', 'bon', 'sau', 'bay', 'tam', 'chin', 'muoi',
    'gio', 'phut', 'ngay', 'thang', 'tuan', 'thoi', 'sang', 'chieu',
    'nha', 'truong', 'lop', 'vien', 'benh', 'ngan', 'hang', 'cho', 'sieu', 'thi',
    'viet', 'ha', 'da', 'mau', 'do', 'vang', 'xanh', 'den', 'trang',
}


def require_api_key(f):
    """Decorator to require API key authentication"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        
        if not api_key:
            return jsonify({'error': 'API key required'}), 401
        
        user = User.query.filter_by(api_key=api_key).first()
        
        if not user:
            return jsonify({'error': 'Invalid API key'}), 401
        
        if not user.is_active:
            return jsonify({'error': 'Account deactivated'}), 403
        
        # Pass user to the route
        kwargs['current_user'] = user
        return f(*args, **kwargs)
    
    return decorated_function


def segment_vietnamese_no_accent(text):
    """Tách từ tiếng Việt không dấu"""
    text = text.lower().strip()
    n = len(text)
    
    dp = [(-1, -1)] * (n + 1)
    dp[0] = (0, 0)
    
    for i in range(1, n + 1):
        for j in range(max(0, i - 15), i):
            word = text[j:i]
            if word in VIETNAMESE_DICT and dp[j][0] != -1:
                if dp[i][0] == -1 or dp[j][0] + 1 > dp[i][0]:
                    dp[i] = (dp[j][0] + 1, j)
    
    if dp[n][0] == -1:
        return list(text)
    
    words = []
    pos = n
    while pos > 0:
        start_pos = dp[pos][1]
        if start_pos == pos:
            break
        words.append(text[start_pos:pos])
        pos = start_pos
    
    words.reverse()
    if pos > 0:
        words.insert(0, text[:pos])
    
    return words if words else [text]


def process_text_with_accent(text):
    """Xử lý thêm dấu cho văn bản"""
    if not ACCENT_MODEL_LOADED:
        return text
    
    try:
        import numpy as np
        
        text_input = text.lower().strip()
        tokens = segment_vietnamese_no_accent(text_input)
        
        # Tokenize
        inputs = accent_tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"]
        subword_tokens = accent_tokenizer.convert_ids_to_tokens(input_ids[0])
        subword_tokens = subword_tokens[1:-1]
        
        # Predict
        with torch.no_grad():
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = accent_model(**inputs)
        
        predictions = outputs["logits"].cpu().numpy()
        predictions = np.argmax(predictions, axis=2)
        predictions = predictions[0][1:-1]
        
        # Merge tokens
        merged_tokens_preds = []
        i = 0
        while i < len(subword_tokens):
            tok = subword_tokens[i]
            label_indexes = {int(predictions[i])}
            if tok.startswith(TOKENIZER_WORD_PREFIX):
                tok_no_prefix = tok[len(TOKENIZER_WORD_PREFIX):]
                cur_word_toks = [tok_no_prefix]
                j = i + 1
                while j < len(subword_tokens) and not subword_tokens[j].startswith(TOKENIZER_WORD_PREFIX):
                    cur_word_toks.append(subword_tokens[j])
                    label_indexes.add(int(predictions[j]))
                    j += 1
                cur_word = "".join(cur_word_toks)
                merged_tokens_preds.append((cur_word, label_indexes))
                i = j
            else:
                merged_tokens_preds.append((tok, label_indexes))
                i += 1
        
        # Get accented words
        accented_words = []
        for word_raw, label_indexes in merged_tokens_preds:
            word_accented = word_raw
            for label_index in label_indexes:
                if label_index < len(label_list):
                    tag_name = label_list[int(label_index)]
                    if '-' in tag_name:
                        raw, vowel = tag_name.split("-", 1)
                        if raw and raw in word_raw:
                            word_accented = word_raw.replace(raw, vowel)
                            break
            accented_words.append(word_accented)
        
        result = " ".join(accented_words).strip()
        if result:
            result = result[0].upper() + result[1:]
            if result[-1] not in ".?!":
                result += "."
        return result
    
    except Exception as e:
        print(f"Accent processing error: {e}")
        return text


@api_bp.route('/status')
def status():
    """API status check (no authentication required)"""
    return jsonify({
        'status': 'ok',
        'version': '2.0',
        'accent_model': 'loaded' if ACCENT_MODEL_LOADED else 'not loaded',
        'timestamp': datetime.utcnow().isoformat()
    })


@api_bp.route('/sign', methods=['POST'])
@require_api_key
def upload_sign(current_user):
    """
    Receive sign language text from Raspberry Pi
    Expected JSON: {"text": "xin chao"}
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400
        
        raw_text = data['text'].strip()
        
        if not raw_text:
            return jsonify({'error': 'Empty text'}), 400
        
        # Process with accent
        processed_text = process_text_with_accent(raw_text)
        
        # Save to database
        conversation = ConversationHistory(
            user_id=current_user.id,
            input_type='sign',
            raw_text=raw_text,
            processed_text=processed_text,
            device_info=request.user_agent.string
        )
        db.session.add(conversation)
        db.session.commit()
        
        return jsonify({
            'status': 'success',
            'type': 'sign',
            'text': raw_text,
            'processed': processed_text,
            'id': conversation.id
        }), 200
    
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@api_bp.route('/speech', methods=['POST'])
@require_api_key
def upload_speech(current_user):
    """
    Receive speech text from Raspberry Pi
    Expected: file upload or JSON with text
    """
    try:
        # Try file upload first
        if 'file' in request.files:
            file = request.files['file']
            content = file.read().decode('utf-8')
            lines = [line.strip() for line in content.split('\n') if line.strip()]
            
            if not lines:
                return jsonify({'error': 'Empty file'}), 400
            
            text = lines[-1]  # Get latest line
        
        # Try JSON
        elif request.is_json:
            data = request.get_json()
            text = data.get('text', '').strip()
            
            if not text:
                return jsonify({'error': 'No text provided'}), 400
        
        else:
            return jsonify({'error': 'Invalid request format'}), 400
        
        # Save to database
        conversation = ConversationHistory(
            user_id=current_user.id,
            input_type='speech',
            raw_text=text,
            processed_text=text,  # Speech already has accents
            device_info=request.user_agent.string
        )
        db.session.add(conversation)
        db.session.commit()
        
        return jsonify({
            'status': 'success',
            'type': 'speech',
            'text': text,
            'processed': text,
            'id': conversation.id
        }), 200
    
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@api_bp.route('/history')
@require_api_key
def get_history(current_user):
    """Get conversation history"""
    limit = request.args.get('limit', 50, type=int)
    input_type = request.args.get('type', 'all')
    
    query = ConversationHistory.query.filter_by(user_id=current_user.id)
    
    if input_type != 'all':
        query = query.filter_by(input_type=input_type)
    
    conversations = query.order_by(ConversationHistory.created_at.desc())\
        .limit(limit)\
        .all()
    
    return jsonify({
        'status': 'success',
        'total': len(conversations),
        'conversations': [conv.to_dict() for conv in conversations]
    })

