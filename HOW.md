# วิธีทำงาน

โปรแกรมล้วน ไม่ใช้ AI รันบน GitHub Actions ตามเวลาใน `.github/workflows/daily.yml` ดึงข้อมูลสาธารณะ (Yahoo Finance, SEC, MOPS ไต้หวัน, EIA, Freddie Mac) คำนวณโมเดลที่ล็อกกติกาไว้ แล้วเขียนหน้าเว็บในโฟลเดอร์ `site/`

- คำตัดสินทางการเกิดเดือนละครั้ง เก็บที่ `model/TODAY/official/` เขียนครั้งเดียว ห้ามแก้
- กติกา: `model/BESTMODEL/FORWARD.md`
- พอร์ตกระดาษเพื่อทดสอบ ไม่ใช่คำแนะนำการลงทุน
