การวิเคราะห์และจัดกลุ่มข้อมูลการใช้ไฟฟ้าด้วยอัลกอริทึม K-Means Clustering

## แหล่งที่มาของข้อมูล
- ชุดข้อมูล: Household Electric Power Consumption (`household_power_consumption.txt`)
- ลิงก์ข้อมูลบน Kaggle: https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set
- การใช้งาน: สุ่มข้อมูล 50,000 แถว (`random_state=42`) ใช้คอลัมน์ Global_active_power และ Voltage

## ผังขั้นตอนการทำงาน
![ผังขั้นตอนการทำงาน](ผังขั้นตอนการทำงาน.png)

## รูปกราฟผลลัพธ์
![K-Means Clustering](Figure_1.png)

## ซอสโค้ด
ดูโค้ดได้ที่ไฟล์ [clustering.py](clustering.py)
