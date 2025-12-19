# 🚀 HƯỚNG DẪN CHẠY SERVER

## ✅ HOÀN TẤT 100%

Tất cả files backend và frontend đã được tạo xong!

## 📦 CÀI ĐẶT

### Bước 1: Cài đặt dependencies

```bash
cd Mediapipe/Mediapipe/unified_server_v2
pip install -r requirements.txt
```

### Bước 2: Khởi tạo database

```bash
python database/db_init.py
```

**Kết quả:**
```
✅ Database tables created successfully!
✅ Default admin account created!
   Username: admin
   Password: admin123
   API Key: [your-generated-key]

⚠️  IMPORTANT: Change password after first login!
```

### Bước 3: Chạy server

```bash
python app.py
```

**Output:**
```
🚀 SIGN LANGUAGE RECOGNITION SERVER V2.0
======================================================================
 🌐 Web Interface:  http://192.168.10.34:5000
 📱 API Endpoint:   http://192.168.10.34:5000/api
 💾 Database:       sqlite:///sign_language.db
======================================================================

📋 Quick Start:
   1. Initialize database: python database/db_init.py
   2. Login with: admin / admin123
   3. Change password after first login!
======================================================================

⚡ Server starting...
```

## 🌐 TRUY CẬP WEBSITE

Mở trình duyệt và truy cập:
```
http://192.168.10.34:5000
```

**Đăng nhập:**
- Username: `admin`
- Password: `admin123`

⚠️ **QUAN TRỌNG:** Đổi mật khẩu ngay sau khi đăng nhập lần đầu!

## 📁 CẤU TRÚC ĐÃ TẠO

```
unified_server_v2/
├── app.py                          ✅ Main application
├── config.py                       ✅ Configuration
├── requirements.txt                ✅ Dependencies
├── README.md                       ✅ Documentation
├── SETUP_GUIDE.md                  ✅ Setup guide
├── RUN_SERVER.md                   ✅ This file
│
├── database/                       ✅ Database layer
│   ├── __init__.py
│   ├── models.py                   ✅ User, History, Activity models
│   └── db_init.py                  ✅ Database initialization
│
├── routes/                         ✅ All routes
│   ├── __init__.py
│   ├── auth.py                     ✅ Login/Register/Logout
│   ├── dashboard.py                ✅ User dashboard
│   ├── profile.py                  ✅ Profile management
│   ├── history.py                  ✅ Conversation history
│   ├── guide.py                    ✅ User guide
│   ├── admin.py                    ✅ Admin panel
│   └── api.py                      ✅ API for Pi client
│
├── utils/                          ✅ Utilities
│   ├── __init__.py
│   ├── decorators.py               ✅ @login_required, @admin_required
│   └── helpers.py                  ✅ Helper functions
│
├── static/                         ✅ Static files
│   └── css/
│       └── main.css                ✅ Empty CSS for customization
│
└── templates/                      ✅ All HTML templates
    ├── base.html                   ✅ Base template
    ├── auth/
    │   ├── login.html              ✅ Login page
    │   └── register.html           ✅ Register page
    ├── dashboard/
    │   └── index.html              ✅ Dashboard
    ├── profile/
    │   ├── index.html              ✅ Profile view
    │   ├── edit.html               ✅ Edit profile
    │   ├── change_password.html    ✅ Change password
    │   └── api_key.html            ✅ API key management
    ├── history/
    │   └── index.html              ✅ Conversation history
    ├── guide/
    │   ├── index.html              ✅ Guide home
    │   ├── alphabet.html           ✅ Sign language alphabet
    │   ├── getting_started.html    ✅ Getting started
    │   ├── raspberry_pi_setup.html ✅ Pi setup guide
    │   └── troubleshooting.html    ✅ Troubleshooting
    ├── admin/
    │   ├── index.html              ✅ Admin dashboard
    │   ├── users.html              ✅ User management
    │   ├── user_detail.html        ✅ User detail
    │   ├── create_user.html        ✅ Create user
    │   └── activities.html         ✅ Activity log
    └── errors/
        ├── 404.html                ✅ Not found
        ├── 403.html                ✅ Forbidden
        └── 500.html                ✅ Server error
```

## 🎯 TÍNH NĂNG ĐÃ CÓ

### 👤 User Features
- ✅ Đăng ký/Đăng nhập/Đăng xuất
- ✅ Dashboard với thống kê cá nhân
- ✅ Xem lịch sử trò chuyện (filter, search, export)
- ✅ Quản lý profile (avatar, info, password)
- ✅ API key cho Raspberry Pi
- ✅ Hướng dẫn đầy đủ với bảng chữ cái

### 👨‍💼 Admin Features
- ✅ Dashboard admin với system statistics
- ✅ Quản lý users (create, view, edit, delete, lock)
- ✅ Xem chi tiết từng user
- ✅ Activity log
- ✅ Toggle admin role
- ✅ Toggle active status

### 🔌 API Features
- ✅ `/api/sign` - Receive sign language text
- ✅ `/api/speech` - Receive speech text
- ✅ `/api/history` - Get history
- ✅ Vietnamese accent processing
- ✅ API key authentication

## 🧪 TEST NGAY

### 1. Test Web Interface

```bash
# Truy cập
http://192.168.10.34:5000

# Login
Username: admin
Password: admin123
```

### 2. Test API

```bash
# Get API status
curl http://192.168.10.34:5000/api/status

# Test sign language (cần API key)
curl -X POST http://192.168.10.34:5000/api/sign \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_API_KEY" \
  -d '{"text": "xin chao"}'

# Response:
# {
#   "status": "success",
#   "text": "xin chao",
#   "processed": "Xin chào."
# }
```

### 3. Test với Raspberry Pi Client

```bash
# Trên Raspberry Pi
python client_pi_full.py \
  --server-host 192.168.10.34 \
  --server-port 5000 \
  --api-key YOUR_API_KEY
```

## 🎨 CUSTOM CSS

File CSS đã được tạo sẵn ở `static/css/main.css` (empty).

Bạn có thể:
1. Tự thiết kế CSS từ đầu
2. Hoặc giữ nguyên Bootstrap 5 như hiện tại
3. Thêm custom styles vào `main.css`

## 📊 DATABASE

SQLite database sẽ được tạo tại:
```
unified_server_v2/sign_language.db
```

**Tables:**
- `users` - User accounts
- `conversation_history` - Sign + Speech history
- `activity_logs` - User activity tracking
- `system_settings` - System configuration

## 🔧 TROUBLESHOOTING

### Port đã được sử dụng
```python
# Trong app.py, đổi port:
app.run(host='0.0.0.0', port=5001)
```

### Database error
```bash
# Xóa và tạo lại
rm sign_language.db
python database/db_init.py
```

### Module not found
```bash
pip install -r requirements.txt
```

## 📞 NEXT STEPS

1. ✅ Chạy server: `python app.py`
2. ✅ Đăng nhập: admin / admin123
3. ✅ Đổi mật khẩu
4. ✅ Lấy API key
5. ✅ Test với Raspberry Pi client
6. ✅ Tùy chỉnh CSS (nếu muốn)

## 🎉 KẾT LUẬN

**Server đã sẵn sàng 100%!**

- ✅ Backend: Hoàn thành
- ✅ Frontend: Hoàn thành
- ✅ Database: Hoàn thành
- ✅ API: Hoàn thành
- ✅ Documentation: Hoàn thành

**Chúc bạn sử dụng thành công! 🚀**

