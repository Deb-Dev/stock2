# Browser Cache Fix Instructions

## Issue
The changes are deployed, but your browser may be caching the old JavaScript file.

## Solution: Hard Refresh

**To force your browser to reload the updated JavaScript:**

### Chrome/Edge (Windows/Linux):
- Press `Ctrl + Shift + R`
- Or `Ctrl + F5`

### Chrome/Edge (Mac):
- Press `Cmd + Shift + R`

### Firefox (Windows/Linux):
- Press `Ctrl + Shift + R`
- Or `Ctrl + F5`

### Firefox (Mac):
- Press `Cmd + Shift + R`

### Safari (Mac):
- Press `Cmd + Option + R`

## Alternative: Clear Browser Cache

1. Open Developer Tools (F12)
2. Right-click the refresh button
3. Select "Empty Cache and Hard Reload"

## Verify Changes Are Loaded

After hard refresh, check the browser console:
1. Press F12 to open Developer Tools
2. Go to Network tab
3. Reload the page
4. Find `app.js` in the list
5. Check the Response - it should contain `maxAttempts = 600`

## What Changed

- **Timeout increased**: Data ingestion jobs now wait up to 20 minutes (600 attempts × 2 seconds)
- **Progress display**: Shows elapsed time and estimated remaining time
- **Better error messages**: More informative timeout messages

The server is running with the updated code. Just need to clear your browser cache!
