import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
from datetime import datetime

def scrape_zelenskyy_intel(max_pages=10):
    """
    Scrapes the public web preview of Lachen's Telegram channel (lachen_writes).
    Matches text against high-threat keywords to flag potential escalations.
    Returns a daily DataFrame with a `telegram_threat_flag`.
    """
    print("Scraping Telegram intelligence from t.me/s/lachen_writes...")
    base_url = "https://t.me/s/lachen_writes"
    keywords = ['загроза', 'ракети', 'шахеди', 'наступ', 'увага', 'небезпека', 'тривог', 'тривога']
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    threat_dates = set()
    current_url = base_url
    
    try:
        for page in range(max_pages):
            response = requests.get(current_url, headers=headers, timeout=10)
            if response.status_code != 200:
                print(f"Warning: Failed to fetch Telegram data. Status: {response.status_code}")
                break
                
            soup = BeautifulSoup(response.text, 'html.parser')
            messages = soup.find_all('div', class_='tgme_widget_message_wrap')
            
            if not messages:
                print("Warning: [SCRAPER FAILED - HTML CHANGED] Could not find any Telegram messages. The HTML structure may have changed.")
                break
                
            for msg in messages:
                text_div = msg.find('div', class_='tgme_widget_message_text')
                date_time = msg.find('time', class_='time')
                
                if text_div and date_time:
                    text_content = text_div.get_text().lower()
                    date_str = date_time.get('datetime') # Format: 2024-05-10T12:34:56+00:00
                    
                    if date_str:
                        # Parse date
                        post_date = pd.to_datetime(date_str).tz_convert('Europe/Kyiv').date()
                        
                        # Check keywords
                        if any(kw in text_content for kw in keywords):
                            threat_dates.add(post_date)
            
            # Find next page link (older messages)
            # The 'before' link is usually at the top of the history
            top_link = soup.find('a', class_='tme_messages_more')
            if top_link and top_link.has_attr('href'):
                current_url = "https://t.me" + top_link['href']
                time.sleep(1) # Be polite
            else:
                break
                
    except Exception as e:
        print(f"Warning: Telegram scraping encountered an error: {e}")
        
    # Create DataFrame from collected threat dates
    if not threat_dates:
        # Return empty DF
        return pd.DataFrame(columns=['telegram_threat_flag'])
        
    df = pd.DataFrame(index=list(threat_dates))
    df['telegram_threat_flag'] = 1
    df.index = pd.to_datetime(df.index)
    df.index.name = 'date'
    
    return df

if __name__ == "__main__":
    df = scrape_zelenskyy_intel(max_pages=2)
    print("Scraped Telegram Flags:")
    print(df)
