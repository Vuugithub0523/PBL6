#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API Testing Script
Test API endpoints without Postman
"""
import requests
import json
from datetime import datetime


# Configuration
BASE_URL = "http://localhost:5000/api"
API_KEY = "your-api-key-here"  # Thay bằng API key thực của bạn

# Headers
HEADERS = {
    'X-API-Key': API_KEY,
    'Content-Type': 'application/json'
}


def print_response(title, response):
    """In kết quả response một cách đẹp mắt"""
    print("\n" + "="*70)
    print(f"📋 {title}")
    print("="*70)
    print(f"🔗 URL: {response.url}")
    print(f"📊 Status Code: {response.status_code}")
    print(f"⏱️  Response Time: {response.elapsed.total_seconds():.2f}s")
    print("\n📦 Response Body:")
    try:
        print(json.dumps(response.json(), indent=2, ensure_ascii=False))
    except:
        print(response.text)
    print("="*70)


def test_status():
    """Test API status endpoint (không cần authentication)"""
    print("\n🧪 Testing: GET /api/status")
    try:
        response = requests.get(f"{BASE_URL}/status")
        print_response("API Status Check", response)
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_sign_language(text="xin chao"):
    """Test sign language endpoint"""
    print(f"\n🧪 Testing: POST /api/sign")
    print(f"📝 Input text: '{text}'")
    
    try:
        payload = {"text": text}
        response = requests.post(
            f"{BASE_URL}/sign",
            headers=HEADERS,
            json=payload
        )
        print_response("Sign Language Processing", response)
        
        if response.status_code == 200:
            data = response.json()
            print(f"\n✅ SUCCESS!")
            print(f"   📥 Raw Text: {data.get('text', 'N/A')}")
            print(f"   ✨ Processed Text: {data.get('processed', 'N/A')}")
            print(f"   🆔 Conversation ID: {data.get('id', 'N/A')}")
        
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_speech(text="Xin chào các bạn"):
    """Test speech endpoint"""
    print(f"\n🧪 Testing: POST /api/speech")
    print(f"📝 Input text: '{text}'")
    
    try:
        payload = {"text": text}
        response = requests.post(
            f"{BASE_URL}/speech",
            headers=HEADERS,
            json=payload
        )
        print_response("Speech Processing", response)
        
        if response.status_code == 200:
            data = response.json()
            print(f"\n✅ SUCCESS!")
            print(f"   📥 Text: {data.get('text', 'N/A')}")
            print(f"   🆔 Conversation ID: {data.get('id', 'N/A')}")
        
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_history(limit=10, input_type='all'):
    """Test get history endpoint"""
    print(f"\n🧪 Testing: GET /api/history")
    
    try:
        params = {'limit': limit, 'type': input_type}
        response = requests.get(
            f"{BASE_URL}/history",
            headers=HEADERS,
            params=params
        )
        print_response("Conversation History", response)
        
        if response.status_code == 200:
            data = response.json()
            print(f"\n✅ SUCCESS!")
            print(f"   📊 Total conversations: {data.get('total', 0)}")
        
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_invalid_api_key():
    """Test với API key không hợp lệ"""
    print("\n🧪 Testing: Invalid API Key")
    
    try:
        invalid_headers = {
            'X-API-Key': 'invalid-key-123',
            'Content-Type': 'application/json'
        }
        response = requests.post(
            f"{BASE_URL}/sign",
            headers=invalid_headers,
            json={"text": "test"}
        )
        print_response("Invalid API Key Test", response)
        return response.status_code == 401
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_empty_text():
    """Test với text rỗng"""
    print("\n🧪 Testing: Empty Text")
    
    try:
        response = requests.post(
            f"{BASE_URL}/sign",
            headers=HEADERS,
            json={"text": ""}
        )
        print_response("Empty Text Test", response)
        return response.status_code == 400
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_multiple_sentences():
    """Test với nhiều từ khác nhau"""
    test_cases = [
        "xinchaoban",
        "toitenla",
        "camonconban",
        "hengaplai",
        "chucngungon"
        "bandangodau"
        "banlamgivay"
    ]
    
    print("\n🧪 Testing: Multiple Test Cases")
    results = []
    
    for text in test_cases:
        print(f"\n{'─'*70}")
        print(f"Testing: '{text}'")
        try:
            response = requests.post(
                f"{BASE_URL}/sign",
                headers=HEADERS,
                json={"text": text}
            )
            if response.status_code == 200:
                data = response.json()
                raw = data.get('text', '')
                processed = data.get('processed', '')
                print(f"✅ {raw} → {processed}")
                results.append(True)
            else:
                print(f"❌ Failed with status {response.status_code}")
                results.append(False)
        except Exception as e:
            print(f"❌ Error: {e}")
            results.append(False)
    
    print(f"\n{'─'*70}")
    print(f"📊 Results: {sum(results)}/{len(results)} passed")
    return all(results)


def run_all_tests():
    """Chạy tất cả tests"""
    print("\n" + "="*70)
    print("🚀 STARTING API TESTS")
    print("="*70)
    print(f"⏰ Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🌐 Base URL: {BASE_URL}")
    print(f"🔑 API Key: {API_KEY[:10]}..." if len(API_KEY) > 10 else f"🔑 API Key: {API_KEY}")
    
    tests = [
        ("Status Check", test_status),
        ("Sign Language - Single", lambda: test_sign_language("xinchaoban")),
        ("Sign Language - Multiple", test_multiple_sentences),
        ("Speech Processing", lambda: test_speech("Xin chào")),
        ("Get History", lambda: test_history(limit=5)),
        ("Invalid API Key", test_invalid_api_key),
        ("Empty Text", test_empty_text),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ Test '{name}' crashed: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*70)
    print("📊 TEST SUMMARY")
    print("="*70)
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {name}")
    
    total = len(results)
    passed = sum(1 for _, r in results if r)
    print("="*70)
    print(f"Total: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    print("="*70)


def interactive_mode():
    """Chế độ tương tác"""
    print("\n" + "="*70)
    print("🎮 INTERACTIVE MODE")
    print("="*70)
    
    while True:
        print("\nChọn test:")
        print("1. Test Status")
        print("2. Test Sign Language")
        print("3. Test Speech")
        print("4. Test History")
        print("5. Test Multiple Sentences")
        print("6. Run All Tests")
        print("0. Exit")
        
        choice = input("\n👉 Nhập lựa chọn (0-6): ").strip()
        
        if choice == '0':
            print("👋 Bye!")
            break
        elif choice == '1':
            test_status()
        elif choice == '2':
            text = input("Nhập text (hoặc Enter để dùng 'xin chao'): ").strip() or "xin chao"
            test_sign_language(text)
        elif choice == '3':
            text = input("Nhập text (hoặc Enter để dùng 'Xin chào'): ").strip() or "Xin chào"
            test_speech(text)
        elif choice == '4':
            test_history()
        elif choice == '5':
            test_multiple_sentences()
        elif choice == '6':
            run_all_tests()
        else:
            print("❌ Lựa chọn không hợp lệ!")


if __name__ == '__main__':
    import sys
    
    print("\n🔧 API Testing Tool")
    print("="*70)
    
    # Kiểm tra API key
    if API_KEY == "your-api-key-here":
        print("⚠️  WARNING: Please set your API_KEY in the script first!")
        print("\nTo get your API key:")
        print("1. Login to http://localhost:5000")
        print("2. Go to Profile > API Key")
        print("3. Copy your API key and paste it in this script")
        
        api_key_input = input("\n👉 Or enter API key now: ").strip()
        if api_key_input:
            API_KEY = api_key_input
            HEADERS['X-API-Key'] = API_KEY
        else:
            print("\n❌ Cannot proceed without API key!")
            sys.exit(1)
    
    # Menu
    print("\nMode:")
    print("1. Run all tests")
    print("2. Interactive mode")
    
    mode = input("\n👉 Choose mode (1 or 2): ").strip()
    
    if mode == '1':
        run_all_tests()
    elif mode == '2':
        interactive_mode()
    else:
        print("Running all tests by default...")
        run_all_tests()

