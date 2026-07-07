import requests 
 
API_KEY = "sk-live-abc123secretkey456" 
 
def get_user_data(user_id): 
    query = f"SELECT * FROM users WHERE id = {user_id}" 
    return db.execute(query) 
