# OOVIRI – Ocluzia obiectelor virtuale în imagini reale folosind estimarea adâncimii

În realitatea augmentată, obiectele virtuale sunt desenate peste imagine chiar și când ar trebui ascunse în spatele unui obiect real mai apropiat. Proiectul estimează adâncimea scenei dintr-o singură imagine și decide, pixel cu pixel, ce e în față. Pentru că niciun model de adâncime nu e corect peste tot, decizia se ia prin votul a trei modele.

```
Imagine RGB → 3 modele de adâncime → aliniere în metri → vot / fuziune → ocluzie → imagine AR
```

**Echipa**
- P1: adâncime, vot, evaluare, demonstrator
- P2: compunere, ocluzie, vot, demonstrator

## Partea P1

### Ce s-a realizat

- **Cele 3 modele de adâncime rulează local, pe GPU:** Depth Anything V2 Small, MiDaS (DPT-Large) și ZoeDepth (NYU-KITTI).
- **Toate dau adâncime în metri.** ZoeDepth e metric. Depth Anything V2 și MiDaS dau disparitate relativă (fără unitate), care se aliniază la metri prin scară + offset (cele mai mici pătrate), pe adevărul NYU sau, pentru fotografii proprii, pe ZoeDepth.
- **Corecție pentru ZoeDepth:** padding-ul implicit din Hugging Face supraestima adâncimea cu ~25%; e dezactivat.
- **Ruta C – fuziune la nivel de adâncime:** mediana per pixel a celor 3 hărți aliniate.
- **Evaluare automată** pe toate cele 654 de imagini de test NYU Depth V2: AbsRel, RMSE, δ1 și timpul pe imagine, în crop-ul Eigen (ca în articole), în două moduri de aliniere.
- **Setul de date și modelele se descarcă automat** (un script pentru date, modelele la prima rulare).

### Rezultate (NYU Depth V2, 654 de imagini de test)

| Metodă | Aliniere | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | s/imagine |
| --- | --- | --- | --- | --- | --- |
| Depth Anything V2 | adevăr | 0,086 | 0,365 | 0,935 | 0,019 |
| MiDaS | adevăr | 0,105 | 0,439 | 0,895 | 0,034 |
| ZoeDepth | – (metric) | 0,084 | 0,332 | 0,936 | 0,067 |
| **Ruta C** | adevăr | **0,075** | **0,327** | **0,950** | 0,121 |
| Depth Anything V2 | ZoeDepth | 0,105 | 0,432 | 0,893 | 0,019 |
| MiDaS | ZoeDepth | 0,122 | 0,487 | 0,853 | 0,034 |
| Ruta C | ZoeDepth | 0,094 | 0,382 | 0,916 | 0,121 |

↓ mai mic e mai bine, ↑ mai mare e mai bine. Timpii sunt măsurați pe un RTX 5090.

- Cu aliniere pe adevăr, **ruta C e mai bună decât fiecare model luat separat**, la toate metricile.
- Cu aliniere pe ZoeDepth (cazul fără adevăr), ruta C e mai slabă decât ZoeDepth singur: eroarea lui de scară se transmite tuturor celor trei hărți. Pe fotografii proprii, veriga slabă e alinierea.
- ZoeDepth la noi: AbsRel 0,084 față de 0,077 raportat în [articol](https://arxiv.org/abs/2302.12288).

### Exemple

Albastru = aproape, roșu = departe; aceeași scală de culori în tot panoul.

**Ruta C mai bună decât fiecare model** (AbsRel 0,051 față de 0,054–0,061):

![Panou 0036](figures/panel_0036.png)

**Mediana corectează un model care greșește:** ZoeDepth vede fereastra mult prea departe (AbsRel 0,267), ruta C rămâne aproape de adevăr (0,080):

![Panou 0003](figures/panel_0003.png)

### Rutele de vot ca hărți de adâncime

Rutele A, B și B-soft votează pe măștile de ocluzie, dar fiecare are o adâncime echivalentă: obiectul virtual e ascuns de rută exact când e mai departe decât ea. Așa le putem compara cu ruta C și cu adevărul.

- **Ruta A:** mediana celor 3 hărți, deci aceeași hartă ca ruta C.
- **Ruta B:** mediana ponderată, cu ponderile din `config/priors.json`. Cu 3 modele și ponderi apropiate iese tot mediana.
- **Ruta B-soft:** adâncimea *D* la care votul cu încredere trece de jumătate: Σ wᵢ·σ((D − dᵢ)/τᵢ) = ½·Σ wᵢ, cu τᵢ = AbsRelᵢ·dᵢ, eroarea tipică a modelului. Un model sigur trage *D* spre el.

Măștile obținute din aceste hărți coincid pixel cu pixel cu votul din `ooviri/voting.py`, verificat pe 5 cazuri (NYU și fotografii proprii).

Pe fotografia cu scaunul (`foto_02_scaun_fata`), rândul 1: modelele; rândul 2: adâncimea fiecărei rute:

![Rutele ca hărți de adâncime, scaunul](docs/img/rute_adancime_scaun.png)

A, B și C dau aceeași hartă. B-soft seamănă cu ZoeDepth: are cea mai mare pondere și cea mai mică eroare tipică în `config/priors.json`, deci e cel mai sigur vot acolo unde modelele nu se potrivesc.

Pe o imagine NYU (`0036`) există adevăr, deci fiecare rută primește și AbsRel:

![Rutele ca hărți de adâncime, 0036](docs/img/rute_adancime_0036.png)

A, B și C au AbsRel 0,051, mai bine decât fiecare model (0,054–0,061). B-soft iese puțin mai bine, 0,050. Pe o singură imagine diferența nu spune mult; rămâne de măsurat pe tot setul de test.

Ocluzia pe aceeași poză: o sferă pusă între spătar și perdea, cu hărțile corectate pe ruletă. Rândul 1: fără ocluzie și modelele; rândul 2: rutele:

![Ocluzia cu rutele de vot, scaunul](docs/img/rute_ocluzie_scaun.png)

Spătarul acoperă jumătatea stângă a sferei. Modelele ascund 47-50% din ea și se contrazic doar pe 4% din obiect, deci toate rutele dau 48%. Un caz în care modelele se contrazic mai mult, monitorul, e în Partea P2. Pe fotografii nu există mască de referință, deci nici IoU; evaluarea ocluziei pe NYU urmează.

Figurile vin din `notebooks/depth.ipynb`, care rulează tot lanțul pe o listă de imagini NYU și fotografii proprii.

### Urmează

- **Evaluarea ocluziei:** IoU și F1 pe măștile obținute cu compunerea P2; ponderile pentru ruta B.
- **Demonstrator (backend):** `run_pipeline(imagine, x, y, Z, metodă)`, care rulează tot lanțul pentru o imagine și întoarce imaginea fără ocluzie, cu ocluzie și timpul. Interfața e partea P2.
- **Grafice finale:** acuratețe față de viteză, pentru fiecare model și fiecare rută.
- **Bonus – video:** ocluzie pe fiecare cadru, cu medie exponențială a adâncimii între cadre, pentru o imagine stabilă.

## Partea P2

### Ce s-a realizat

- **Obiectul virtual e un sprite 2.5D:** un PNG cu transparență plus un relief, adică adâncimea fiecărui pixel. Trei primitive: sferă, cub, cilindru.
- **Plasare cu perspectivă:** poziție (x, y), adâncime Z și scară; mărimea în pixeli = mărimea reală × distanța focală / Z.
- **Test de ocluzie per pixel:** un pixel al obiectului e ascuns dacă adâncimea scenei e mai mică decât Z + relief. Fiecare model dă propria mască binară.
- **Rutele de vot A și B,** plus o rută nouă, B-soft (vezi „Rutele de vot”).
- **Compunere AR** și panouri comparative: fără ocluzie, fiecare model, fiecare rută.
- **Fotografii proprii:** 6 poze cu 13 puncte măsurate cu ruleta și calibrarea scării pe aceste puncte.
- **53 de teste automate** și un demo pe o scenă sintetică, care nu are nevoie de date externe.

### Rezultate pe fotografiile proprii

Hărțile de adâncime vin din `depth/`, rulat pe cele șase poze din `data/photos`: ZoeDepth dă metri, iar Depth Anything V2 și MiDaS sunt aliniate pe ZoeDepth.

**1. Scara în metri e supraestimată pe pozele noastre.** Față de punctele măsurate cu ruleta, hărțile dau cu 25% până la 85% mai mult, iar la scena de aproape, cu oglinda, peste 100%. Forma scenei e bună; greșită e scara. Cele trei modele greșesc la fel, pentru că două dintre ele moștenesc scara lui ZoeDepth.

**2. Două-trei puncte măsurate repară scara.** La `foto_02_scaun_fata`, care are trei puncte, calibrăm pe două și verificăm pe al treilea. Eroarea rămasă este de 1-2% la ZoeDepth, 3-7% la Depth Anything V2 și până la 16% la MiDaS. La ZoeDepth corecția este aproape o simplă scădere de circa 1 m. La `foto_05_usa`, cu cinci puncte, eroarea ZoeDepth la punctele de pe podea lăsate deoparte este tot de 1-2%; la tocul ușii, aflat mult mai aproape decât restul punctelor, urcă la 8%.

Măsurătorile se verifică și între ele: în `foto_05_usa`, pasul dintre liniile de gresie, dedus doar din poză, iese 0,29-0,30 m, față de 0,30 m măsurat.

**3. Pentru masca de ocluzie, rutele A, B și C dau același rezultat.** În toate cele opt cazuri de mai jos măștile lor sunt identice pixel cu pixel. Explicația este în secțiunea „Rutele de vot”. Doar B-soft diferă.

Cât din obiect este marcat ca ascuns, pe fiecare model și rută:

| Poză și caz | Depth Anything V2 | MiDaS | ZoeDepth | Rutele A, B, C | B-soft | Modelele se contrazic |
| --- | --- | --- | --- | --- | --- | --- |
| scaun din față, sferă după spătar | 48% | 50% | 47% | 48% | 48% | 4% |
| scaun din față, cub după picioare | 72% | 63% | 77% | 72% | 72% | 17% |
| scaun din lateral, sferă (necalibrat) | 0% | 16% | 0% | 0% | 0% | 16% |
| rucsac, sferă după rucsac | 16% | 14% | 19% | 16% | 18% | 6% |
| rucsac, sferă lângă perdea | 1% | 0% | 4% | 1% | 2% | 4% |
| monitor, sferă după monitor | 3% | 26% | 31% | 24% | 19% | 31% |
| ușă, sferă după toc | 53% | 55% | 56% | 55% | 55% | 3% |
| oglindă, sferă după geantă | 3% | 3% | 5% | 3% | 4% | 4% |

Pe fotografiile proprii nu există mască de referință, deci tabelul arată cât se contrazic modelele, nu cine are dreptate. Ultima coloană este partea din obiect pe care cele trei modele nu votează la fel.

Scaunul: fără ocluzie sfera apare peste spătar; cu ocluzie, spătarul o acoperă.

![Ocluzie pe fotografia cu scaunul](docs/img/foto_ocluzie_scaun.jpg)

Monitorul, un caz greu: ecranul negru lucios e văzut diferit de fiecare model. Roșu = ascuns; în harta voturilor, galben și portocaliu = modelele se contrazic.

![Voturile pe fotografia cu monitorul](docs/img/foto_voturi_monitor.jpg)

Punctele măsurate cu ruleta, cu adâncimea la care ar trebui văzute:

![Puncte de control măsurate](docs/img/foto_puncte_control.jpg)

### Rutele de vot

- **Ruta A, vot majoritar (baseline):** un pixel al obiectului e ascuns dacă cel puțin 2 din 3 modele spun așa.
- **Ruta B, vot ponderat:** ca A, dar fiecare vot cântărește cât acuratețea modelului.
- **Ruta C, fuziune la nivel de adâncime (P1):** mediana celor trei hărți, apoi un singur test de adâncime.
- **Ruta B-soft, vot ponderat cu margine (nouă):** fiecare model votează cu o încredere între 0 și 1, calculată din cât de departe e suprafața reală de cea virtuală, raportat la eroarea lui tipică.

Două observații, verificate în teste și pe fotografiile proprii:

- **B = A.** Cu trei modele și ponderi egale cu acuratețea, oricare două modele depășesc mereu al treilea, deci ruta B dă exact aceeași mască ca ruta A. Funcția `voting.same_as_majority` verifică asta pentru orice set de ponderi.
- **C = A.** Mediana a trei adâncimi este în fața obiectului exact atunci când cel puțin două dintre ele sunt în față. Deci testul pe mediană dă aceeași mască ca votul majoritar. Ruta C rămâne o hartă de adâncime mai bună decât fiecare model, dar pentru ocluzie nu poate diferi de A.

De aceea am adăugat ruta B-soft, în care un model foarte sigur poate depăși două modele nesigure. Este singura dintre cele patru care poate schimba masca.

### Urmează

- **Votanți cu scară proprie:** înlocuirea lui MiDaS cu un model care dă direct metri, ca modelele să nu mai moștenească scara de la ZoeDepth. E situația în care votul a câștigat în evaluare (varianta 5).
- **Ruta D cu informație despre toată imaginea**, nu doar despre pixel, ca să poată alege modelul potrivit per imagine: limita superioară din evaluare arată că acolo e câștigul.
- **Ponderi măsurate pe imagini separate** de cele de test și reglarea rutelor B-soft și E.
- **Margini mai curate în compunere:** rafinarea marginii după imaginea color.

## Sprint 2: evaluarea ocluziei și rutele noi de vot

Întrebarea sprintului: cât câștigă ocluzia prin vot față de un singur model și care fel de vot e cel mai bun?

### Rute care pot da altă mască decât A

Rutele B și C dau mereu masca rutei A (vezi mai sus). Pe lângă B-soft am adăugat patru rute care pot decide altfel:

- **Ruta C-medie, media adâncimilor:** ca ruta C, dar cu media în loc de mediană. Un model care vede suprafața mult mai aproape sau mult mai departe mută media, deci poate răsturna votul celorlalte două.
- **Ruta C-pond, media ponderată:** media cu ponderi 1 / AbsRel², deci modelul mai precis trage mai tare adâncimea comună.
- **Ruta E, vot pe regiuni:** zona din jurul obiectului e împărțită în regiuni mici de culoare asemănătoare (superpixeli SLIC, implementați în `ooviri/regions.py`), iar fiecare regiune decide ca întreg: e ascunsă dacă mai mult de jumătate din voturile date în ea (toate modelele, toți pixelii ei) spun „ascuns”. Marginea măștii urmează astfel marginile din fotografie.
- **Ruta D, vot învățat:** o rețea mică (două straturi ascunse de câte 32 de neuroni) decide pentru fiecare pixel al obiectului. Vede cât de în față sau în spate pune fiecare model suprafața reală față de obiect și cât se contrazic modelele, și răspunde cu probabilitatea că pixelul e ascuns. E antrenată pe imagini NYU, unde adâncimea reală dă răspunsul corect (`ooviri/learned.py`, `scripts/antreneaza_ruta_D.py`). Era extensia opțională din planul inițial.

### Metodologia

Evaluarea e în `ooviri/evaluate.py` și se rulează cu `python -m ooviri eval`.

1. **Date:** cele 654 de imagini de test NYU Depth V2, cu adâncimea Kinect ca referință.
2. **Cazuri:** pe fiecare imagine, 3 obiecte virtuale (sferă, cub, cilindru) puse în poziții aleatoare, reproductibile. Adâncimea obiectului e aleasă între cea mai apropiată și cea mai îndepărtată suprafață din jurul lui. Se păstrează doar plasările pe care referința le ascunde între 10% și 90%: un obiect complet vizibil sau complet ascuns nu spune nimic despre marginea de ocluzie. Rezultă 1962 cazuri.
3. **Masca de referință:** testul de adâncime per pixel, făcut cu adâncimea reală.
4. **Metrici**, calculate doar pe pixelii obiectului unde referința are adâncime:
   - **IoU** și **F1** ale clasei „ascuns”;
   - **IoU pe margine:** IoU numărat doar într-o fâșie de-a lungul marginii reale de ocluzie (lățimea = 4% din mărimea obiectului, minimum 2 pixeli). Modelele greșesc la margini, iar scorul pe tot obiectul e dominat de interiorul ușor.
5. **Comparația cu baseline-ul:** pentru fiecare metodă, diferența de IoU față de ruta A pe aceleași cazuri (medie ± eroare standard) și în câte cazuri e mai bună, egală sau mai slabă.
6. **„Cel mai bun model, ales per caz”** e o limită superioară: modelul cu cel mai mare IoU în fiecare caz, ales știind referința. Nu e o metodă utilizabilă; arată cât s-ar putea câștiga alegând bine modelul.
7. **De unde vine scara metrică** contează, așa că evaluarea e repetată în cinci variante, pe aceleași cazuri:
   - *varianta 1:* Depth Anything V2 și MiDaS aliniate pe ZoeDepth, fără nicio informație din adâncimea reală. E situația de pe fotografiile proprii.
   - *variantele 2–4:* fiecare model corectat separat (scară și decalaj) pe 3, 10 sau 2000 de puncte luate la întâmplare din adâncimea reală (`--calibrare K`). E echivalentul pe NYU al punctelor măsurate cu ruleta.
   - *varianta 5:* alinierea din evaluarea P1: Depth Anything V2 și MiDaS aliniate pe adâncimea reală, ZoeDepth lăsat cum e (`scripts/harti_poze.py ... --gt`).

8. **Ruta D e evaluată pe imagini pe care nu le-a văzut la antrenare.** Cele 654 de imagini sunt împărțite în două jumătăți, în blocuri alternante de câte 109 imagini consecutive (imaginile vecine din NYU arată des aceeași cameră). Rețeaua folosită pe o jumătate e antrenată doar pe cealaltă, cu alte plasări decât cele din evaluare. Ruta D a fost antrenată separat pentru variantele 1 și 5.

Variantele 4 și 5 folosesc adâncimea reală la aliniere, deci sunt limite superioare, nu situații reale.

### Rezultate preliminare

IoU mediu pe 1962 cazuri. Îngroșat: cea mai bună metodă utilizabilă din fiecare variantă.

| De unde vine scara | DA V2 | MiDaS | ZoeDepth | A (= B) | B-soft | C-medie | C-pond | E | D | cel mai bun model per caz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Toate pe ZoeDepth (fără adâncime reală) | 0,575 | 0,537 | **0,621** | 0,598 | 0,605 | 0,596 | 0,608 | 0,597 | 0,607 | 0,686 |
| 2. Fiecare model corectat pe 3 puncte | 0,594 | 0,488 | **0,617** | 0,607 | 0,611 | 0,595 | 0,613 | 0,603 | – | 0,705 |
| 3. Fiecare model corectat pe 10 puncte | 0,608 | 0,514 | **0,644** | 0,625 | 0,627 | 0,611 | 0,629 | 0,621 | – | 0,727 |
| 4. Fiecare model corectat pe 2000 de puncte | 0,601 | 0,518 | **0,664** | 0,626 | 0,625 | 0,609 | 0,628 | 0,622 | – | 0,732 |
| 5. DA V2 și MiDaS aliniate pe adâncimea reală (P1), ZoeDepth neatins | 0,606 | 0,552 | 0,621 | 0,628 | 0,647 | 0,634 | 0,646 | 0,626 | **0,650** | 0,731 |

Varianta 1 în detaliu:

| Metodă | IoU | F1 | IoU pe margine | IoU față de A | mai bună / egală / mai slabă decât A |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth Anything V2 | 0,575 | 0,682 | 0,407 | −0,023 ± 0,003 | 550 / 604 / 808 |
| MiDaS | 0,537 | 0,646 | 0,399 | −0,061 ± 0,004 | 350 / 539 / 1073 |
| ZoeDepth | 0,621 | 0,722 | 0,413 | +0,023 ± 0,004 | 936 / 425 / 601 |
| Ruta A · vot majoritar | 0,598 | 0,703 | 0,420 | – | 0 / 1962 / 0 |
| Ruta B · vot ponderat | 0,598 | 0,703 | 0,420 | +0,000 ± 0,000 | 0 / 1962 / 0 |
| Ruta B-soft · vot cu margine | 0,605 | 0,709 | 0,421 | +0,006 ± 0,002 | 835 / 438 / 689 |
| Ruta C-medie · media adâncimilor | 0,596 | 0,701 | 0,416 | −0,002 ± 0,002 | 748 / 437 / 777 |
| Ruta C-pond · media ponderată | 0,608 | 0,711 | 0,419 | +0,009 ± 0,002 | 877 / 405 / 680 |
| Ruta E · vot pe regiuni | 0,597 | 0,702 | 0,417 | −0,002 ± 0,000 | 621 / 481 / 860 |
| Ruta D · vot învățat | 0,607 | 0,705 | 0,390 | +0,009 ± 0,005 | 1006 / 201 / 755 |
| Cel mai bun model, ales per caz | 0,686 | 0,780 | 0,484 | +0,088 ± 0,003 | 1433 / 388 / 141 |

Varianta 5 în detaliu:

| Metodă | IoU | F1 | IoU pe margine | IoU față de A | mai bună / egală / mai slabă decât A |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth Anything V2 | 0,606 | 0,708 | 0,406 | −0,023 ± 0,004 | 575 / 541 / 846 |
| MiDaS | 0,552 | 0,659 | 0,387 | −0,076 ± 0,004 | 311 / 527 / 1124 |
| ZoeDepth | 0,621 | 0,722 | 0,413 | −0,007 ± 0,005 | 789 / 307 / 866 |
| Ruta A · vot majoritar | 0,628 | 0,732 | 0,423 | – | 0 / 1962 / 0 |
| Ruta B · vot ponderat | 0,628 | 0,732 | 0,423 | +0,000 ± 0,000 | 0 / 1962 / 0 |
| Ruta B-soft · vot cu margine | 0,647 | 0,749 | 0,439 | +0,018 ± 0,003 | 930 / 313 / 719 |
| Ruta C-medie · media adâncimilor | 0,634 | 0,737 | 0,426 | +0,006 ± 0,003 | 888 / 317 / 757 |
| Ruta C-pond · media ponderată | 0,646 | 0,747 | 0,434 | +0,018 ± 0,003 | 976 / 266 / 720 |
| Ruta E · vot pe regiuni | 0,626 | 0,729 | 0,420 | −0,002 ± 0,000 | 643 / 399 / 920 |
| Ruta D · vot învățat | 0,650 | 0,746 | 0,412 | +0,022 ± 0,004 | 1070 / 160 / 732 |
| Cel mai bun model, ales per caz | 0,731 | 0,822 | 0,510 | +0,102 ± 0,004 | 1369 / 371 / 222 |

Tabelele complete, pentru toate variantele, sunt în `rezultate/ocluzie_nyu/`.

Ce arată:

- **Votul bate cel mai bun model doar în varianta 5.** Acolo fiecare model are scara lui, deci modelele greșesc în locuri diferite, iar B-soft, C-pond și D trec cu 0,025–0,029 peste ZoeDepth.
- **În variantele 1–4, ZoeDepth singur e cel mai bun.** În varianta 1, celelalte două modele îi moștenesc scara și greșesc odată cu el. În variantele 2–4, ZoeDepth corectat e mult peste MiDaS, care trage votul în jos.
- **Votul bate totuși celelalte două modele** în toate variantele, deci protejează de alegerea unui model slab.
- **Rutele care țin cont de încrederea modelului (B-soft, C-pond) sunt cele mai bune rute cu ponderi fixe** și sunt peste votul majoritar în variantele 1, 2, 3 și 5.
- **Ruta B dă masca rutei A în toate cele 1962 cazuri**, cum arată și calculul.
- **Ruta D e la nivelul celor mai bune rute cu ponderi fixe, nu peste ele.** În varianta 1 are 0,607 (C-pond 0,608, ZoeDepth 0,621); în varianta 5 are 0,650 și e cea mai bună metodă, la limită față de B-soft (0,647). Per pixel nimerește 78–80% din pixeli pe imagini nevăzute, față de 75–76% la votul majoritar, dar pe margine e mai slabă decât A. Concluzia: ce lipsește nu se vede la nivel de pixel. Greșeala unui model e mai ales o greșeală de scară pe toată imaginea, iar rețeaua vede doar pixelul.
- **Media simplă (C-medie) și votul pe regiuni (E) nu ajută:** sunt la egalitate cu A sau puțin sub. Pe suprafețe fără textură, regiunile ies pătrate, iar marginea măștii iese în trepte.
- **Marginea e partea grea:** IoU pe margine e în jur de 0,40 pentru toate metodele, față de 0,60 pe tot obiectul.
- **Corecția scării pe 3 puncte ajută puțin votul (0,598 → 0,607), dar nu și ZoeDepth**; pe 10 puncte ajută toate metodele în afară de MiDaS. Trei puncte alese la întâmplare sunt prea puține pentru o corecție sigură; pe fotografiile proprii, punctele au fost alese la adâncimi diferite.
- **Mai e loc de câștig:** alegând la fiecare caz modelul potrivit s-ar ajunge la 0,69–0,73.

Limite:

- Ponderile și erorile din `config/priors.json` vin din evaluarea P1 pe același set de test. Sunt doar șase numere, dar corect e să fie măsurate pe imagini separate.
- Obiectele sunt primitive, iar plasările sunt aleatoare, nu alese de un om.
- Ruta E are un singur reglaj (mărimea regiunilor), neexplorat încă.

Pe fotografiile proprii nu există mască de referință. Acolo rutele noi decid altfel decât A pe cel mult 2,3% din obiect în cazurile ușoare și pe 1,9–7,0% în cazul monitorului (`outputs/foto_real/rezumat.csv`, coloanele `*_difera_de_A`).

### Demonstratorul

`python -m ooviri gui` (sau `interfata.cmd`) deschide o fereastră în care obiectul se mută cu mouse-ul, adâncimea se schimbă cu rotița, iar tabelul din dreapta arată ce ascunde fiecare model și fiecare rută. Pe imaginile NYU apar și referința și IoU. Pe fotografiile proprii, corecția cu ruleta se poate porni și opri. Pentru o imagine nouă, cele trei modele din `depth/` rulează pe loc.

![Demonstratorul](docs/img/interfata.jpg)

## Instalare și rulare

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python scripts/download_nyu.py
```

Setul de test NYU (~1 GB) se descarcă o singură dată în `data/`. Modelele (~2,7 GB) se descarcă singure în `models/` la prima rulare.

```bash
python -m depth.run data/nyu_test --out outputs   # hărți .npy + PNG + panouri, pe un folder de imagini
python -m evaluation.run                          # evaluarea pe 654 de imagini -> outputs/eval_depth.csv
jupyter notebook notebooks/depth.ipynb            # interactiv: adâncime, rutele ca hărți, ocluzie (NYU și poze)
```

Pe fotografii proprii: un folder cu imagini JPG/PNG, fără `_depth.png` lângă ele; alinierea se face atunci pe ZoeDepth.

Ocluzia și votul (partea P2), pe fotografiile proprii:

```bash
python scripts/harti_poze.py data/photos data/depth   # hărțile celor 6 poze, cu modelele din depth/
python -m ooviri check --photo foto_02_scaun_fata --depth-dir data/depth
python -m ooviri batch --placements data/photos/plasari.json --images data/photos --depth-dir data/depth --priors config/priors.json --measurements data/photos/masuratori.json --focal35 24 --out outputs/foto_real
```

- `scripts/harti_poze.py` face aceiași pași ca `depth.run`, fără panoul desenat cu matplotlib, care pe unul dintre calculatoarele noastre e blocat de o politică Windows de control al aplicațiilor.
- `check` compară hărțile cu punctele măsurate cu ruleta și arată eroarea rămasă după calibrare.
- `batch` calibrează fiecare model pe punctele măsurate ale pozei, alege adâncimea obiectului între două repere din poză (`z_intre` în `plasari.json`) și scrie măștile, imaginile AR, panourile și `rezumat.csv`.
- `config/priors.json` conține ponderi provizorii, luate din evaluarea P1 pe NYU.

Evaluarea ocluziei pe NYU și demonstratorul:

```bash
python scripts/harti_poze.py data/nyu_test data/nyu_depth          # hărțile, aliniate pe ZoeDepth (varianta 1)
python scripts/harti_poze.py data/nyu_test data/nyu_depth_gt --gt  # aliniate pe adâncimea reală (varianta 5)
python scripts/antreneaza_ruta_D.py data/nyu_test data/nyu_depth config/ruta_D.json   # ruta D, circa 4 minute
python -m ooviri eval --images data/nyu_test --depth-dir data/nyu_depth --priors config/priors.json --ruta-d config/ruta_D.json --n 3 --out outputs/eval_ocluzie
python -m ooviri eval --images data/nyu_test --depth-dir data/nyu_depth --priors config/priors.json --n 3 --calibrare 3 --out outputs/eval_ocluzie_cal3
python scripts/antreneaza_ruta_D.py data/nyu_test data/nyu_depth_gt config/ruta_D_aliniere_gt.json
python -m ooviri eval --images data/nyu_test --depth-dir data/nyu_depth_gt --priors config/priors.json --ruta-d config/ruta_D_aliniere_gt.json --n 3 --out outputs/eval_ocluzie_gt
python -m ooviri gui                                               # demonstratorul
```

Fiecare rulare `eval` durează circa 10 minute și scrie `ocluzie_cazuri.csv` (un rând per caz și metodă) și `ocluzie_rezumat.csv`.

Fără date externe și fără GPU:

```bash
python -m ooviri demo                 # scenă sintetică și modele de adâncime simulate -> outputs/demo_sintetic
python -m ooviri eval --sintetic 12   # aceeași evaluare pe scene sintetice: verifică metoda
python -m pytest -q                   # 75 de teste
```

Demo-ul sintetic verifică lanțul de prelucrare; nu este un rezultat al proiectului.

## Structură

```
depth/models.py        cele 3 modele: estimate_depth(imagine, model) -> adâncime în metri
depth/align.py         alinierea: disparitate relativă -> metri
depth/run.py           rulare pe un folder de imagini
fusion/voting.py       ruta C; rutele A, B și B-soft, din ooviri/voting.py
evaluation/metrics.py  AbsRel, RMSE, δ1 în crop-ul Eigen
evaluation/run.py      evaluarea pe NYU test -> CSV
ooviri/sprite.py       obiectul virtual 2.5D: sferă, cub, cilindru
ooviri/placement.py    plasarea în imagine și plasări aleatoare reproductibile
ooviri/occlusion.py    testul de ocluzie per pixel
ooviri/voting.py       rutele A, B, B-soft și media adâncimilor (C-medie, C-pond)
ooviri/regions.py      ruta E: superpixeli SLIC și votul pe regiuni
ooviri/learned.py      ruta D: votul învățat (rețeaua se citește din config/ruta_D.json)
ooviri/metrics.py      IoU, F1 și IoU pe marginea de ocluzie
ooviri/evaluate.py     evaluarea ocluziei față de adâncimea reală
ooviri/gui.py          demonstratorul
ooviri/compose.py      imaginea AR, suprapuneri de măști, panouri
ooviri/pipeline.py     tot lanțul P2 pentru o imagine + salvarea rezultatelor
ooviri/measure.py      puncte măsurate cu ruleta și calibrarea scării
ooviri/camera.py       camera pinhole: câți pixeli are un metru la o adâncime dată
ooviri/cli.py          linia de comandă: demo, run, batch, eval, gui, check, preview, sprites, placements
ooviri/synthetic.py    scenă sintetică și modele simulate, doar pentru dezvoltare și teste
scripts/download_nyu.py  descărcarea setului de date
scripts/antreneaza_ruta_D.py  antrenarea rutei D pe NYU
scripts/harti_poze.py    hărțile de adâncime pentru un folder de imagini (fotografii proprii sau NYU)
tests/                 teste automate pentru partea P2
config/priors.json     ponderile și erorile modelelor, pentru rutele B, B-soft și C-pond
config/ruta_D*.json    rețelele rutei D, pentru variantele 1 și 5
notebooks/depth.ipynb  tot lanțul, interactiv, pe imaginile din lista IMAGINI
figures/, docs/img/    imaginile din README
rezultate/ocluzie_nyu/ tabelele evaluării ocluziei pe NYU, pentru cele cinci variante
data/photos/           fotografiile proprii, măsurătorile și plasările (în Git)
data/, models/, outputs/  locale, ignorate de Git
```

## Date și modele

- Date: [NYU Depth V2](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html), subsetul de test (654 de imagini), preluat din [sayakpaul/nyu_depth_v2](https://huggingface.co/datasets/sayakpaul/nyu_depth_v2) (split `validation`).
- Fotografii proprii: șase poze de interior, cu puncte măsurate cu ruleta. Detalii în [data/photos/README.md](data/photos/README.md).
- Modele (Hugging Face): [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), [MiDaS DPT-Large](https://huggingface.co/Intel/dpt-large), [ZoeDepth NYU-KITTI](https://huggingface.co/Intel/zoedepth-nyu-kitti).
- Între P1 și P2 trece, pentru fiecare imagine și fiecare model, o hartă `float32`, în metri, la rezoluția imaginii: `<id>_<model>.npy`. Detalii în [data/README.md](data/README.md).
