import pymysql
import pandas as pd
from config import DB_CONFIG

def fetch_ratings_from_db():
    conn = pymysql.connect(
        host=DB_CONFIG['host'],
        port=DB_CONFIG['port'],
        user=DB_CONFIG['user'],
        password=DB_CONFIG['password'],
        database=DB_CONFIG['dbname']
    )

    query = """
        SELECT user_id,
               boarding_house_id,
               rating
        FROM testimonials
        WHERE rating IS NOT NULL
        AND deleted_at IS NULL
    """

    df = pd.read_sql(query, conn)
    conn.close()
    return df
