# Frontend Human Rules - AI-Generated Na Lage
# EXISTING UI RULE: templates/index.html ko kabhi overwrite mat karo. Naya frontend hamesha templates_new/ me naya file banao.

## AI-Generated Lagta Hai - Ye MAT Karo:
- Purple / Blue / Pink gradient background + gradient button
- Hero me bade centered text + '✨ AI-Powered' 'Revolutionize' 'Supercharge' jaisa word
- 3 cards ek line me, har card me emoji icon + 'Lorem ipsum' jaisa generic text
- Glassmorphism har jagah, har button rounded-full + shadow-xl
- Har section me 'Features' 'Why Choose Us' 'Testimonials' same pattern
- Generic stock photo + centered hero + 'Get Started' button
- Har jagah same spacing, same font Inter, same Tailwind default
- Emoji spam: 🚀 ✨ 💡 🔥 har line me

## Human-Made Lagta Hai - Ye KARO:
- Colors: Muted, real palette. White #FAFAF8, Black #111, Ek accent: Dark Green #0F7A4D ya Brick #C2410C. Gradient KABHI NAHI.
- Typography: Ek serif headline (Georgia / Fraunces) + Ek sans body (Inter / System). Size me farak rakho: H1 32px, Body 15px, Meta 12px grey.
- Layout: Asymmetric. Left 60% text, Right 40% image/data. Har section same template mat banao. Kabhi list, kabhi table, kabhi 2-column.
- Content: Real data likho. 'Somi - 12 chats, 3 docs pinned' jaisa real. Fake testimonial mat banao.
- Details: Small meta text, dividers, borders #E8E6E1, small badges, real timestamps, real names.
- Buttons: Ek primary Black button, baaki text-link. Har jagah bada gradient button nahi.
- Imperfection: Thoda uneven spacing, ek section me sirf text, ek me sirf table. Human log perfect grid nahi banate.
- No AI Words: 'AI-Powered', 'Cutting-edge', 'Seamless', 'Unlock' mat likho. Seedha likho: 'File daalo, summary lo.'
- Images: Agar image chahiye toh real product screenshot / real data table dikhao, generic Unsplash hero mat lagao.

## Existing UI Protection:
- templates/index.html = LOCKED. Isko edit karne se pehle user se pucho 'Existing UI badlu?'
- Naya frontend = templates_new/<page-name>.html me banao
- app.py me naya route add karo: @app.get('/<page-name>') -> templates_new file serve karo. Purana '/' route mat badlo.
- CSS: Existing UI ka CSS copy mat karo, naya page apna khud ka simple CSS rakhega.
