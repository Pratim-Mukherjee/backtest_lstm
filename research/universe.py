"""Nifty 50 members. Check after each NSE rebalance (end of March and September)."""
INDEX = "nifty 50"
STOCKS = """adanient adaniports apollohosp asianpaint axisbank bajaj-auto bajfinance bajajfinsv bel
bhartiartl bse cipla coalindia drreddy eichermot eternal grasim hcltech hdfcbank hdfclife hindalco
hindunilvr icicibank indigo infy itc jiofin jswsteel kotakbank lt m&m maruti maxhealth nestleind ntpc
ongc powergrid reliance sbilife shriramfin sbin sunpharma tcs tataconsum tmpv tatasteel techm titan
trent ultracemco""".split()
SYMBOLS = [INDEX] + STOCKS
