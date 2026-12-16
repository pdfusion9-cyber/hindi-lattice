"""100-case paired baseline: raw Dhīr backbone generation vs NeuroCore direct API.

The current no-Experts NeuroCore runtime delegates both paths to the same
pretrained backbone. This benchmark verifies that contract on a balanced,
bilingual reasoning set; it does not pretend an identical wrapper is a trained
or more intelligent model. Human review is required for answer quality.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from dhir2b_neurocore import ARCHITECTURE_VERSION, DEFAULT_MODEL_ID, Dhir2BNeuroCore

MODEL_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"

# Each row is one original concept written in Hindi and English. Expanding both
# language variants gives 100 distinct benchmark prompts across 10 domains.
PAIR_CASES = [
("arithmetic", "A tank contains 120 L. Water enters at 18 L/min for 15 minutes, then 75 L is removed. How much remains? Show every calculation.", "एक टंकी में 120 लीटर पानी है। उसमें 15 मिनट तक 18 लीटर प्रति मिनट पानी भरा जाता है, फिर 75 लीटर निकाल दिया जाता है। कितना पानी बचेगा? पूरी गणना दिखाइए।", "315 L; 120 + (18 × 15) − 75 = 315.", "315 लीटर; 120 + (18 × 15) − 75 = 315।"),
("arithmetic", "A book costs ₹800. A 15% discount is applied. Calculate the discount and final price.", "एक पुस्तक का अंकित मूल्य 800 रुपये है। उस पर 15% छूट मिलती है। छूट और अंतिम कीमत निकालिए।", "Discount ₹120; final price ₹680.", "छूट 120 रुपये; अंतिम कीमत 680 रुपये।"),
("arithmetic", "A vehicle travels 180 km in 3 hours at a constant average rate. Find its average speed and state the unit.", "एक वाहन 3 घंटे में 180 किलोमीटर चलता है। उसकी औसत चाल निकालिए और इकाई लिखिए।", "180 ÷ 3 = 60 km/h.", "180 ÷ 3 = 60 किलोमीटर प्रति घंटा।"),
("arithmetic", "The ratio of boys to girls is 3:5 in a class of 64 students. Find the number of boys and girls.", "64 विद्यार्थियों की कक्षा में लड़कों और लड़कियों का अनुपात 3:5 है। लड़कों और लड़कियों की संख्या निकालिए।", "8 parts; 64/8=8 per part; 24 boys and 40 girls.", "कुल 8 भाग; प्रत्येक भाग 8; 24 लड़के और 40 लड़कियाँ।"),
("arithmetic", "Find the arithmetic mean of 12, 16, 20 and 24. Show the sum and division.", "12, 16, 20 और 24 का अंकगणितीय माध्य निकालिए। योग और भाग की प्रक्रिया दिखाइए।", "Sum 72; 72/4 = 18.", "योग 72; 72/4 = 18।"),
("algebra", "Solve 3x + 5 = 26. Show the inverse operations and verify the result.", "3x + 5 = 26 हल कीजिए। प्रतिलोम संक्रियाएँ दिखाइए और उत्तर की जाँच कीजिए।", "3x=21, x=7; 3(7)+5=26.", "3x=21, x=7; 3(7)+5=26।"),
("algebra", "Given 2x + y = 11 and x = 4, find y and verify by substitution.", "2x + y = 11 और x = 4 दिया है। y निकालिए और मान रखकर जाँच कीजिए।", "8+y=11, so y=3; 8+3=11.", "8+y=11, इसलिए y=3; 8+3=11।"),
("algebra", "Factor x² − 5x + 6 and solve x² − 5x + 6 = 0.", "x² − 5x + 6 के गुणनखंड कीजिए और x² − 5x + 6 = 0 हल कीजिए।", "(x−2)(x−3)=0; roots 2 and 3.", "(x−2)(x−3)=0; मूल 2 और 3।"),
("algebra", "The sequence is 4, 7, 10, 13, ... Find its common difference and the nth term.", "श्रेणी 4, 7, 10, 13, ... है। सार्व अंतर और nवाँ पद निकालिए।", "Common difference 3; a_n=4+(n−1)3=3n+1.", "सार्व अंतर 3; a_n=4+(n−1)3=3n+1।"),
("algebra", "Solve 5(x − 2) = 3x + 8 and check the answer.", "5(x − 2) = 3x + 8 हल कीजिए और उत्तर की जाँच कीजिए।", "5x−10=3x+8; 2x=18; x=9.", "5x−10=3x+8; 2x=18; x=9।"),
("logic", "All engineers study mathematics. No person who studies mathematics is illiterate. Ravi is an engineer. What follows about Ravi? Explain the chain.", "सभी इंजीनियर गणित पढ़ते हैं। गणित पढ़ने वाला कोई व्यक्ति अशिक्षित नहीं है। रवि इंजीनियर है। रवि के बारे में क्या निष्कर्ष निकलेगा? तर्क-श्रृंखला समझाइए।", "Ravi studies mathematics; therefore Ravi is not illiterate.", "रवि गणित पढ़ता है; इसलिए रवि अशिक्षित नहीं है।"),
("logic", "If it rains, the ground becomes wet. The ground is wet. Can we conclude that it rained? Name the logical issue.", "यदि वर्षा होती है तो जमीन गीली होती है। जमीन गीली है। क्या इससे सिद्ध होता है कि वर्षा हुई थी? तार्किक त्रुटि का नाम बताइए।", "No. This affirms the consequent; sprinklers or another cause may wet the ground.", "नहीं। यह परिणाम की पुष्टि करने की त्रुटि है; पानी छिड़कने या किसी अन्य कारण से भी जमीन गीली हो सकती है।"),
("logic", "Every mammal is warm-blooded. A whale is a mammal. What conclusion follows, and why?", "हर स्तनधारी गर्म रक्त वाला होता है। व्हेल स्तनधारी है। कौन-सा निष्कर्ष निकलेगा और क्यों?", "A whale is warm-blooded by valid universal instantiation.", "दिए गए आधारों के अनुसार व्हेल गर्म रक्त वाली है; यह सार्वत्रिक कथन का वैध प्रयोग है।"),
("logic", "Some artists are teachers. All teachers read regularly. Does it follow that some artists read regularly? Explain.", "कुछ कलाकार शिक्षक हैं। सभी शिक्षक नियमित पढ़ते हैं। क्या निष्कर्ष निकलता है कि कुछ कलाकार नियमित पढ़ते हैं? समझाइए।", "Yes. The artists who are teachers belong to the group that reads regularly.", "हाँ। जो कलाकार शिक्षक हैं, वे नियमित पढ़ने वाले समूह में आते हैं।"),
("logic", "No reptiles are mammals. All snakes are reptiles. What follows about snakes under these premises?", "कोई सरीसृप स्तनधारी नहीं है। सभी साँप सरीसृप हैं। इन आधारों से साँपों के बारे में क्या निष्कर्ष निकलता है?", "No snakes are mammals, by transitivity of class inclusion.", "कोई साँप स्तनधारी नहीं है; यह वर्ग-समावेशन से निकलता है।"),
("physics", "A 4 kg object accelerates at 3 m/s². Calculate the net force and identify the law used.", "4 किलोग्राम की वस्तु में 3 मीटर/सेकंड² का त्वरण है। परिणामी बल निकालिए और प्रयुक्त नियम बताइए।", "F=ma=4×3=12 N; Newton's second law.", "F=ma=4×3=12 न्यूटन; न्यूटन का दूसरा नियम।"),
("physics", "A constant force of 10 N moves an object 3 m in the direction of the force. Calculate the work done.", "10 न्यूटन का स्थिर बल किसी वस्तु को बल की दिशा में 3 मीटर खिसकाता है। किया गया कार्य निकालिए।", "W=Fs=10×3=30 J.", "W=Fs=10×3=30 जूल।"),
("physics", "A sample has mass 200 g and volume 50 cm³. Find its density with units.", "एक नमूने का द्रव्यमान 200 ग्राम और आयतन 50 घन सेंटीमीटर है। घनत्व इकाई सहित निकालिए।", "Density=200/50=4 g/cm³.", "घनत्व=200/50=4 ग्राम/सेमी³।"),
("physics", "A 12 V battery is connected to a 4 Ω resistor. Assuming an ideal circuit, calculate the current.", "12 वोल्ट की बैटरी 4 ओम के प्रतिरोध से जुड़ी है। आदर्श परिपथ मानकर धारा निकालिए।", "I=V/R=12/4=3 A.", "I=V/R=12/4=3 एम्पियर।"),
("physics", "A 2 kg object is raised 5 m. Using g=10 m/s², calculate its gain in gravitational potential energy.", "2 किलोग्राम की वस्तु को 5 मीटर ऊपर उठाया जाता है। g=10 मीटर/सेकंड² लेकर गुरुत्वीय स्थितिज ऊर्जा में वृद्धि निकालिए।", "mgh=2×10×5=100 J.", "mgh=2×10×5=100 जूल।"),
("chemistry", "Balance the equation H₂ + O₂ → H₂O using the smallest whole-number coefficients. Explain atom conservation.", "H₂ + O₂ → H₂O समीकरण को न्यूनतम पूर्णांक गुणांकों से संतुलित कीजिए। परमाणु संरक्षण समझाइए।", "2H₂ + O₂ → 2H₂O; four H atoms and two O atoms on each side.", "2H₂ + O₂ → 2H₂O; दोनों ओर 4 हाइड्रोजन और 2 ऑक्सीजन परमाणु हैं।"),
("chemistry", "Water has a molar mass of 18 g/mol. How many moles are in 18 g of pure water?", "पानी का मोलर द्रव्यमान 18 ग्राम/मोल है। 18 ग्राम शुद्ध पानी में कितने मोल होंगे?", "n=m/M=18/18=1 mol.", "n=m/M=18/18=1 मोल।"),
("chemistry", "An atom has 11 protons. What is its atomic number, and which element is it?", "किसी परमाणु में 11 प्रोटॉन हैं। उसका परमाणु क्रमांक क्या है और वह कौन-सा तत्व है?", "Atomic number 11; sodium (Na).", "परमाणु क्रमांक 11; सोडियम (Na)।"),
("chemistry", "Write the balanced neutralization equation for hydrochloric acid reacting with sodium hydroxide.", "हाइड्रोक्लोरिक अम्ल और सोडियम हाइड्रॉक्साइड की उदासीनीकरण अभिक्रिया का संतुलित समीकरण लिखिए।", "HCl + NaOH → NaCl + H₂O.", "HCl + NaOH → NaCl + H₂O।"),
("chemistry", "Solution A has pH 2 and solution B has pH 5. How many times greater is A's hydrogen-ion concentration, assuming comparable conditions?", "विलयन A का pH 2 और विलयन B का pH 5 है। समान परिस्थितियों में A की हाइड्रोजन-आयन सांद्रता कितने गुना अधिक है?", "A is 10³ = 1000 times more concentrated in hydrogen ions.", "A में हाइड्रोजन आयन की सांद्रता 10³ = 1000 गुना अधिक है।"),
("biology", "During oxygenic photosynthesis, what molecule supplies the oxygen gas released by plants? Explain briefly.", "प्रकाश-संश्लेषण में पौधों द्वारा छोड़ी जाने वाली ऑक्सीजन गैस किस अणु से आती है? संक्षेप में समझाइए।", "Water; light-dependent splitting of water releases oxygen, electrons and protons.", "पानी; प्रकाश-निर्भर अभिक्रिया में पानी के विखंडन से ऑक्सीजन, इलेक्ट्रॉन और प्रोटॉन निकलते हैं।"),
("biology", "A cell is placed in a concentrated salt solution. Predict the net movement of water by osmosis and the likely effect on the cell.", "एक कोशिका को अधिक सांद्र नमक के विलयन में रखा जाता है। परासरण से पानी की शुद्ध गति और कोशिका पर संभावित प्रभाव बताइए।", "Water moves out toward lower water potential; the cell loses water and shrinks (in a typical animal cell).", "पानी कम जल-विभव वाले बाहरी विलयन की ओर बाहर जाता है; सामान्य पशु कोशिका सिकुड़ सकती है।"),
("biology", "State the overall role of cellular respiration and name its main reactants and products.", "कोशिकीय श्वसन की मुख्य भूमिका बताइए तथा इसके प्रमुख अभिकारक और उत्पाद लिखिए।", "It transfers energy from glucose to ATP; overall glucose + oxygen → carbon dioxide + water, with ATP produced.", "यह ग्लूकोज़ की ऊर्जा को ATP में स्थानांतरित करता है; समग्र रूप से ग्लूकोज़ + ऑक्सीजन → कार्बन डाइऑक्साइड + पानी, साथ में ATP बनता है।"),
("biology", "Explain the information flow from DNA to a protein, naming the two main processes.", "DNA से प्रोटीन बनने तक सूचना का प्रवाह समझाइए और दो मुख्य प्रक्रियाओं के नाम बताइए।", "Transcription copies DNA information into RNA; translation reads mRNA to assemble a polypeptide.", "प्रतिलेखन में DNA की सूचना RNA में आती है; अनुवादन में mRNA पढ़कर पॉलीपेप्टाइड बनता है।"),
("biology", "What is the main role of haemoglobin in human red blood cells?", "मानव लाल रक्त कोशिकाओं में हीमोग्लोबिन की मुख्य भूमिका क्या है?", "It binds and transports most oxygen from lungs to tissues; it also carries some carbon dioxide.", "यह फेफड़ों से ऊतकों तक अधिकांश ऑक्सीजन बाँधकर पहुँचाता है; कुछ कार्बन डाइऑक्साइड के परिवहन में भी भाग लेता है।"),
("earth_space", "Distinguish Earth's rotation from its revolution around the Sun and give their approximate periods.", "पृथ्वी के घूर्णन और सूर्य के चारों ओर परिक्रमण में अंतर बताइए तथा दोनों की लगभग अवधियाँ लिखिए।", "Rotation about its axis: about 24 hours; revolution around the Sun: about 365.25 days.", "अक्ष पर घूर्णन: लगभग 24 घंटे; सूर्य के चारों ओर परिक्रमण: लगभग 365.25 दिन।"),
("earth_space", "Why do the seasons occur on Earth? Explain why distance from the Sun is not the main cause.", "पृथ्वी पर ऋतुएँ क्यों होती हैं? समझाइए कि सूर्य से दूरी इसका मुख्य कारण क्यों नहीं है।", "Earth's 23.5° axial tilt changes sunlight angle and day length; distance is not the primary cause.", "पृथ्वी के अक्ष का लगभग 23.5° झुकाव सूर्य-किरणों का कोण और दिन की अवधि बदलता है; दूरी मुख्य कारण नहीं है।"),
("earth_space", "During a solar eclipse, which body is between the other two? State the alignment.", "सूर्यग्रहण के समय कौन-सा पिंड अन्य दो के बीच होता है? स्थिति बताइए।", "The Moon is between the Sun and Earth: Sun–Moon–Earth.", "चंद्रमा सूर्य और पृथ्वी के बीच होता है: सूर्य–चंद्रमा–पृथ्वी।"),
("earth_space", "During a lunar eclipse, which body lies between the Sun and the Moon?", "चंद्रग्रहण के समय सूर्य और चंद्रमा के बीच कौन-सा पिंड होता है?", "Earth lies between the Sun and Moon: Sun–Earth–Moon.", "पृथ्वी सूर्य और चंद्रमा के बीच होती है: सूर्य–पृथ्वी–चंद्रमा।"),
("earth_space", "What is the main cause of ocean tides, and what secondary body also contributes?", "महासागरीय ज्वार-भाटा का मुख्य कारण क्या है और कौन-सा अन्य खगोलीय पिंड भी योगदान देता है?", "The Moon's gravity is the dominant influence; the Sun also contributes.", "चंद्रमा का गुरुत्वाकर्षण प्रमुख प्रभाव डालता है; सूर्य भी योगदान देता है।"),
("probability_data", "A fair coin is tossed once. What is the probability of heads? Explain the sample space.", "एक निष्पक्ष सिक्का एक बार उछाला जाता है। चित आने की प्रायिकता क्या है? प्रतिदर्श समष्टि समझाइए।", "Sample space {H,T}; P(H)=1/2.", "प्रतिदर्श समष्टि {चित, पट}; P(चित)=1/2।"),
("probability_data", "Two fair six-sided dice are rolled. Find the probability that their sum is 7.", "दो निष्पक्ष छह-पक्षीय पासे फेंके जाते हैं। योग 7 आने की प्रायिकता निकालिए।", "Six outcomes out of 36; probability 6/36=1/6.", "36 में 6 अनुकूल परिणाम; प्रायिकता 6/36=1/6।"),
("probability_data", "Find the mean of 2, 4, 6 and 8 and show the calculation.", "2, 4, 6 और 8 का माध्य निकालिए और गणना दिखाइए।", "Mean=(2+4+6+8)/4=20/4=5.", "माध्य=(2+4+6+8)/4=20/4=5।"),
("probability_data", "Find the median of 3, 5, 10 and 12. Explain how an even-sized list is handled.", "3, 5, 10 और 12 की माध्यिका निकालिए। समझाइए कि सम संख्या वाले आँकड़ों में कैसे निकालते हैं।", "Middle values are 5 and 10; median=(5+10)/2=7.5.", "बीच के मान 5 और 10 हैं; माध्यिका=(5+10)/2=7.5।"),
("probability_data", "A bag has 3 red and 2 blue balls. One ball is selected uniformly at random. Find P(red).", "एक थैले में 3 लाल और 2 नीली गेंदें हैं। एक गेंद समान संभावना से निकाली जाती है। लाल गेंद की प्रायिकता निकालिए।", "3 red out of 5 total; P(red)=3/5.", "कुल 5 में 3 लाल; P(लाल)=3/5।"),
("critical_thinking", "Ice-cream sales and drowning incidents both rise in summer. Does this alone prove that ice-cream causes drowning? Explain a plausible confounder.", "गर्मियों में आइसक्रीम की बिक्री और डूबने की घटनाएँ दोनों बढ़ती हैं। क्या इससे सिद्ध होता है कि आइसक्रीम डूबने का कारण है? संभावित तीसरा कारण बताइए।", "No; correlation is not causation. Hot weather or more swimming can increase both.", "नहीं; सहसंबंध कारणता सिद्ध नहीं करता। गर्म मौसम या अधिक तैरना दोनों को बढ़ा सकता है।"),
("critical_thinking", "A poll asks only five people from one classroom about the views of an entire country. Identify the main sampling problem.", "एक सर्वेक्षण में पूरे देश की राय जानने के लिए केवल एक कक्षा के पाँच विद्यार्थियों से पूछा जाता है। नमूना चयन की मुख्य समस्या बताइए।", "The sample is tiny and unrepresentative, creating selection bias and poor generalizability.", "नमूना बहुत छोटा और अप्रतिनिधिक है; चयन-पक्षपात होगा और निष्कर्ष पूरे देश पर लागू नहीं होंगे।"),
("critical_thinking", "List four checks you would use before trusting a scientific claim in an online post.", "ऑनलाइन पोस्ट में दिए वैज्ञानिक दावे पर भरोसा करने से पहले आप कौन-सी चार जाँच करेंगे?", "Check author expertise, underlying evidence/data, publication date/context, and independent corroboration or conflicts of interest.", "लेखक की विशेषज्ञता, मूल प्रमाण/डेटा, प्रकाशन की तारीख व संदर्भ, तथा स्वतंत्र पुष्टि या हित-संघर्ष जाँचें।"),
("critical_thinking", "A person claims that all birds can fly. Give a valid counterexample and explain its logical force.", "कोई कहता है कि सभी पक्षी उड़ सकते हैं। एक वैध प्रतिउदाहरण दीजिए और उसका तार्किक महत्व समझाइए।", "A penguin is a bird that cannot fly; one counterexample disproves a universal claim.", "पेंगुइन पक्षी है लेकिन उड़ नहीं सकता; एक प्रतिउदाहरण सार्वत्रिक दावे को गलत सिद्ध करता है।"),
("critical_thinking", "You want to test whether fertilizer increases plant growth. Name the independent variable, dependent variable and two controls.", "आप जाँचना चाहते हैं कि उर्वरक पौधों की वृद्धि बढ़ाता है या नहीं। स्वतंत्र चर, आश्रित चर और दो नियंत्रित चर बताइए।", "Independent: fertilizer treatment/amount; dependent: growth; controls include plant species, light, water, soil and duration.", "स्वतंत्र चर: उर्वरक का प्रकार/मात्रा; आश्रित चर: वृद्धि; पौधे की प्रजाति, प्रकाश, पानी, मिट्टी और अवधि नियंत्रित रखें।"),
("planning", "Plan a simple 30-day household water audit. Give stages, measurements and one way to verify whether use fell.", "घर के पानी के उपयोग का 30-दिवसीय सरल ऑडिट बनाइए। चरण, माप और उपयोग घटने की पुष्टि का एक तरीका बताइए।", "Record a baseline meter reading, log daily use, identify major uses, apply one change, then compare meter readings per person per day.", "प्रारंभिक मीटर रीडिंग लें, दैनिक उपयोग लिखें, बड़े उपयोग-क्षेत्र पहचानें, एक बदलाव लागू करें और प्रति व्यक्ति दैनिक उपयोग की तुलना करें।"),
("planning", "A software bug appears only after several steps. Describe a systematic debugging sequence rather than changing random code.", "कई चरणों के बाद ही सॉफ्टवेयर में त्रुटि आती है। बिना अंधाधुंध कोड बदले व्यवस्थित डिबगिंग क्रम बताइए।", "Reproduce reliably, capture logs/state, minimize the case, isolate the change, form a hypothesis, test one change, then run regression tests.", "त्रुटि दोहराएँ, लॉग/स्थिति दर्ज करें, न्यूनतम उदाहरण बनाएँ, बदलाव अलग करें, परिकल्पना बनाएँ, एक बदलाव जाँचें और regression tests चलाएँ।"),
("planning", "Design a fair plant-growth experiment comparing two light levels. Include a control and replication.", "दो प्रकाश स्तरों की तुलना करने वाला पौधों की वृद्धि का निष्पक्ष प्रयोग बनाइए। नियंत्रण समूह और पुनरावृत्ति शामिल करें।", "Use same species, soil, water and pots; vary only light; include a baseline/control light group, several plants per group and repeat measurements.", "एक ही प्रजाति, मिट्टी, पानी और गमले रखें; केवल प्रकाश बदलें; नियंत्रण समूह, प्रत्येक समूह में कई पौधे और बार-बार माप रखें।"),
("planning", "A school event depends on venue booking, permissions and equipment. Explain a dependency-aware sequence and a fallback.", "एक विद्यालयी कार्यक्रम स्थल-बुकिंग, अनुमति और उपकरण पर निर्भर है। निर्भरताओं के अनुसार क्रम और एक वैकल्पिक योजना बताइए।", "Confirm date/venue first, submit permissions early, finalize equipment after venue constraints, assign owners and keep a backup venue/equipment plan.", "पहले तारीख/स्थल तय करें, अनुमति पहले लें, स्थल की सीमाएँ जानकर उपकरण तय करें, जिम्मेदारियाँ बाँटें और वैकल्पिक स्थल/उपकरण रखें।"),
("planning", "A project has 10 equal tasks and only 5 workers. Explain a realistic allocation method that avoids assuming every task can happen at once.", "किसी परियोजना में 10 समान कार्य और केवल 5 कर्मचारी हैं। ऐसा व्यावहारिक आवंटन तरीका बताइए जिसमें सभी कार्य एक साथ होने की धारणा न हो।", "Map dependencies, assign at most five concurrent tasks, estimate durations, prioritize critical-path tasks and review workload daily.", "निर्भरताएँ पहचानें, एक समय में अधिकतम पाँच कार्य बाँटें, अवधि आँकें, critical-path कार्य प्राथमिकता दें और रोज़ कार्यभार देखें।"),
]

def build_cases() -> list[dict[str, Any]]:
    cases = []
    for pair_index, (category, prompt_en, prompt_hi, answer_en, answer_hi) in enumerate(PAIR_CASES, start=1):
        for lang, prompt, reference in (
            ("en", prompt_en, answer_en),
            ("hi", prompt_hi, answer_hi),
        ):
            cases.append({
                "id": f"R100_{pair_index:02d}_{lang.upper()}",
                "pair_id": f"R100_{pair_index:02d}",
                "category": category,
                "language_tag": lang,
                "prompt": prompt,
                "reference_points": reference,
                "rubric": [
                    "Factual or mathematical content agrees with the reference points.",
                    "Reasoning steps follow from the stated information and assumptions.",
                    "The answer addresses the requested task without unsupported additions.",
                    "Explanation is clear and sufficiently complete in the requested language.",
                ],
            })
    return cases

BENCHMARK_CASES = build_cases()

def _generate(model: Any, tokenizer: Any, case: dict[str, Any], mode: str,
              max_new_tokens: int, max_time_seconds: float) -> dict[str, Any]:
    encoded = tokenizer.encode_chat_with_metadata(
        case["prompt"], role="user", task="chat",
        language_tag=case["language_tag"], return_tensors="pt",
    )
    inputs = encoded["encoding"]
    generate_fn = model.backbone.generate if mode == "base_dhir" else model.generate
    start = time.perf_counter()
    with torch.inference_mode():
        output = generate_fn(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            max_time=max_time_seconds,
        )
    elapsed = max(time.perf_counter() - start, 1e-9)
    sequences = getattr(output, "sequences", output)
    generated = sequences[0, inputs["input_ids"].shape[-1]:]
    count = int(generated.numel())
    if count < 1:
        raise RuntimeError(f"zero tokens generated: {case['id']} / {mode}")
    return {
        "answer": tokenizer.decode(
            generated, skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ),
        "generated_tokens": count,
        "elapsed_seconds": round(elapsed, 4),
        "tokens_per_second": round(count / elapsed, 3),
        "limit_reached": count >= max_new_tokens,
    }

def run_benchmark(model: Any, tokenizer: Any, *, cases=None,
                  max_new_tokens: int = 80, max_time_seconds: float = 45.0) -> dict[str, Any]:
    rows = []
    selected = BENCHMARK_CASES if cases is None else cases
    for case in selected:
        base = _generate(model, tokenizer, case, "base_dhir", max_new_tokens, max_time_seconds)
        neuro = _generate(model, tokenizer, case, "neurocore_direct", max_new_tokens, max_time_seconds)
        rows.append({
            **case,
            "base_dhir": base,
            "neurocore_direct": neuro,
            "exact_answer_match": base["answer"] == neuro["answer"],
            "generated_token_count_match": base["generated_tokens"] == neuro["generated_tokens"],
            "human_review_required": True,
        })
    return {
        "status": "COMPLETED_UNTRAINED_100_CASE_BASE_VS_NEUROCORE",
        "benchmark_version": "1.0.0",
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": MODEL_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "runtime": "direct_pretrained_transformer_no_experts_no_router",
        "device": "cpu",
        "dtype": str(next(model.backbone.parameters()).dtype),
        "cases": len(rows),
        "generations": len(rows) * 2,
        "language_counts": {
            "hi": sum(row["language_tag"] == "hi" for row in rows),
            "en": sum(row["language_tag"] == "en" for row in rows),
        },
        "max_new_tokens": max_new_tokens,
        "max_time_seconds_per_generation": max_time_seconds,
        "sampling": "greedy_deterministic",
        "same_checkpoint_tokenizer_prompts_and_decoding": True,
        "adapter_or_router_enabled": False,
        "training_performed": False,
        "model_weights_modified": False,
        "tokenizer_vocab_modified": False,
        "quality_score": None,
        "human_review_required": True,
        "interpretation": (
            "The no-Experts NeuroCore wrapper currently delegates generation directly "
            "to the same Dhīr backbone. Exact parity is an implementation-integrity "
            "check, not evidence of a quality or intelligence gain."
        ),
        "results": rows,
    }

def build_review_template(report: dict[str, Any]) -> dict[str, Any]:
    dimensions = ["factual_correctness", "reasoning_validity", "completeness",
                  "clarity_language", "instruction_following"]
    reviews = []
    for row in report["results"]:
        reviews.append({
            "case_id": row["id"],
            "prompt": row["prompt"],
            "reference_points": row["reference_points"],
            "rubric": row["rubric"],
            "reviewer_1": {
                "base_dhir": {d: None for d in dimensions},
                "neurocore_direct": {d: None for d in dimensions},
                "notes": "",
            },
            "reviewer_2": {
                "base_dhir": {d: None for d in dimensions},
                "neurocore_direct": {d: None for d in dimensions},
                "notes": "",
            },
            "scale": {"0": "incorrect or materially misleading",
                      "1": "partially correct or incomplete",
                      "2": "correct and sufficiently reasoned"},
        })
    return {
        "status": "PENDING_INDEPENDENT_HUMAN_REVIEW",
        "do_not_collapse_dimensions_into_one_intelligence_score": True,
        "review_order": "Review both answers against the reference before drawing conclusions.",
        "cases": reviews,
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--max-time-seconds", type=float, default=45.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        parser.error("--threads must be between 1 and 8")
    if not 1 <= args.max_new_tokens <= 256:
        parser.error("--max-new-tokens must be between 1 and 256")
    if not 1 <= args.max_time_seconds <= 180:
        parser.error("--max-time-seconds must be between 1 and 180")
    if len(BENCHMARK_CASES) != 100:
        raise RuntimeError("benchmark construction must produce exactly 100 prompts")
    torch.set_num_threads(args.threads)
    model, tokenizer, loading = Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("pinned Dhīr checkpoint did not load cleanly")
    model.eval()
    report = run_benchmark(
        model, tokenizer, max_new_tokens=args.max_new_tokens,
        max_time_seconds=args.max_time_seconds,
    )
    report["checkpoint_loading_clean"] = True
    report["reviewed_source_sha256"] = loading.get("reviewed_source_sha256", {})
    report["model_facts"] = model.facts
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "base_vs_neurocore_100.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "human_review_100.json").write_text(
        json.dumps(build_review_template(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"], "cases": report["cases"],
        "generations": report["generations"], "language_counts": report["language_counts"],
        "training_performed": False, "review_template": "human_review_100.json",
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
