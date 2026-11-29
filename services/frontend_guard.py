import re

def check_frontend_ai_look(html: str):
    issues = []
    if 'linear-gradient' in html.lower() or 'bg-gradient' in html:
        issues.append('Gradient mila - human UI me gradient mat use karo')
    if 'AI-Powered' in html or 'Revolutionize' in html or 'Supercharge' in html:
        issues.append('AI buzzword mila - seedha likho')
    if html.count('✨') > 1 or html.count('🚀') > 1:
        issues.append('Emoji spam - max 1-2 emoji')
    if 'Lorem ipsum' in html:
        issues.append('Lorem ipsum - real content likho')
    if 'templates/index.html' in html and 'overwrite' in html.lower():
        issues.append('Existing UI overwrite mat karo')
    return issues
