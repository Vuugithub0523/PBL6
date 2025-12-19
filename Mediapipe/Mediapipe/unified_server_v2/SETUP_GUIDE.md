# 🚀 HƯỚNG DẪN SETUP SERVER V2.0

## ✅ Checklist Setup

### Bước 1: Cài đặt dependencies
```bash
cd unified_server_v2
pip install -r requirements.txt
```

### Bước 2: Khởi tạo database
```bash
python database/db_init.py
```

Kết quả:
```
✅ Database tables created successfully!
✅ Default admin account created!
   Username: admin
   Password: admin123
   API Key: [key-của-bạn]
```

### Bước 3: Tạo thư mục templates (nếu chưa có)
```bash
mkdir -p templates/auth
mkdir -p templates/dashboard
mkdir -p templates/profile
mkdir -p templates/history
mkdir -p templates/guide
mkdir -p templates/admin
mkdir -p templates/errors
```

### Bước 4: Tạo thư mục static
```bash
mkdir -p static/css
mkdir -p static/js
mkdir -p static/images/avatars
mkdir -p static/images/guide
mkdir -p static/uploads/sign
mkdir -p static/uploads/speech
```

### Bước 5: Tạo file CSS trống (để bạn customize)
```bash
touch static/css/main.css
touch static/css/auth.css
touch static/css/admin.css
```

### Bước 6: Copy ảnh hướng dẫn sign language
Copy các ảnh a.jpg, b.jpg, c.jpg, ... vào `static/images/guide/`

### Bước 7: Chạy server
```bash
python app.py
```

## 📝 Template Files Cần Tạo

Tôi đã tạo sẵn các routes, giờ cần tạo templates HTML tương ứng:

### Cấu trúc templates tối thiểu:
```
templates/
├── base.html                    # ✅ CẦN TẠO
├── auth/
│   ├── login.html              # ✅ CẦN TẠO
│   └── register.html           # ✅ CẦN TẠO
├── dashboard/
│   └── index.html              # ✅ CẦN TẠO
├── profile/
│   ├── index.html              # ✅ CẦN TẠO
│   ├── edit.html
│   ├── change_password.html
│   └── api_key.html
├── history/
│   └── index.html              # ✅ CẦN TẠO
├── guide/
│   ├── index.html              # ✅ CẦN TẠO
│   ├── alphabet.html
│   └── getting_started.html
├── admin/
│   ├── index.html              # ✅ CẦN TẠO
│   ├── users.html
│   ├── user_detail.html
│   ├── create_user.html
│   └── activities.html
└── errors/
    ├── 404.html                # ✅ CẦN TẠO
    ├── 403.html
    └── 500.html
```

## 🎨 CSS Structure (TỰ CUSTOMIZE)

```css
/* static/css/main.css */
/* Bạn tự thiết kế theo ý muốn */
/* Có thể dùng Bootstrap 5 hoặc Tailwind CSS */

/* Gợi ý: */
:root {
    --primary-color: #5882aa;
    --secondary-color: #466786;
    --success-color: #28a745;
    --danger-color: #dc3545;
}

body {
    font-family: 'Segoe UI', Arial, sans-serif;
    /* Thêm styles của bạn */
}
```

## 🔧 Các file config đã tạo

✅ **app.py** - Main application
✅ **config.py** - Configuration  
✅ **requirements.txt** - Dependencies
✅ **database/models.py** - Database models
✅ **database/db_init.py** - Database initialization
✅ **routes/auth.py** - Authentication routes
✅ **routes/dashboard.py** - Dashboard routes
✅ **routes/profile.py** - Profile routes
✅ **routes/history.py** - History routes
✅ **routes/guide.py** - Guide routes
✅ **routes/admin.py** - Admin routes
✅ **routes/api.py** - API routes
✅ **utils/decorators.py** - Decorators
✅ **utils/helpers.py** - Helper functions

## 📱 Test API với curl

### 1. Get API Status
```bash
curl http://192.168.10.34:5000/api/status
```

### 2. Upload Sign Language (cần API key)
```bash
curl -X POST http://192.168.10.34:5000/api/sign \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_API_KEY" \
  -d '{"text": "xin chao"}'
```

### 3. Upload Speech
```bash
curl -X POST http://192.168.10.34:5000/api/speech \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_API_KEY" \
  -d '{"text": "Xin chào các bạn"}'
```

## 🎯 Next Steps

1. ✅ Đã tạo xong backend (routes, models, API)
2. 🔄 **Đang cần:** Tạo templates HTML
3. 🔄 **Đang cần:** Thiết kế CSS
4. ⏭️ Test toàn bộ hệ thống
5. ⏭️ Deploy production

## 💡 Tips

- Dùng Bootstrap 5 CDN để nhanh: https://getbootstrap.com
- Hoặc tự design với CSS thuần
- Templates chỉ cần HTML đơn giản, không cần phức tạp
- Focus vào chức năng trước, UI sau

## 🆘 Nếu gặp lỗi

### Import error
```bash
# Đảm bảo đang ở đúng thư mục
cd unified_server_v2
python app.py
```

### Database error
```bash
# Xóa và tạo lại
rm sign_language.db
python database/db_init.py
```

### Module not found
```bash
# Cài lại dependencies
pip install -r requirements.txt
```

---

**Bạn muốn tôi tạo templates HTML cơ bản ngay bây giờ không?**

Tôi có thể tạo:
1. ✅ base.html (template chính)
2. ✅ login.html
3. ✅ register.html
4. ✅ dashboard/index.html
5. ✅ Các templates còn lại

Hoặc bạn muốn tự design từ đầu?

