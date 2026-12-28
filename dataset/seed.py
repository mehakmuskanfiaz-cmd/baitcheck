"""Synthetic starter messages. Each template is one group, so variants never cross the train/test split."""
FRAUD = """Your {bank} account is locked. Verify your details at {url} now
{bank} alert: unusual login. Confirm your password at {url} or lose access
Dear customer your debit card is blocked. Call {phone} and share your PIN
Your {bank} KYC has expired. Update at {url} today to avoid suspension
Congratulations! You won {money} in our lucky draw. Claim at {url}
You are selected for a {money} prize. Send a processing fee to {phone}
Winner! Your number won a car. Reply with your ID card number to claim
Free gift waiting for you. Pay only delivery charges at {url}
I sent a code to your phone by mistake. Please send me the OTP
{bank} security: share the verification code you received to cancel the transaction
Your SIM will be deactivated. Reply with the {n} digit code we just sent
To stop an unauthorised payment tell our agent your OTP at {phone}
Your parcel is held. Pay {money} customs fee at {url}
Payment of {money} is pending. Approve the request and enter your PIN to receive it
I transferred {money} to you by mistake, kindly return it to {phone} urgently
Unpaid toll of {money}. Pay immediately at {url} to avoid a fine
Hi mum I lost my phone. Send {money} to this number {phone} urgently
Earn {money} daily from home. Deposit a joining fee to start today
Your loan of {money} is approved. Pay insurance charges first to {phone}
Double your money in {n} days with our crypto plan. Invest at {url}
Tax refund of {money} available. Submit your card details at {url}
Your wallet will be suspended. Log in at {url} and confirm your PIN
You qualify for government relief cash. Register with your bank details at {url}
Your electricity will be cut tonight. Call {phone} and pay the bill now"""
LEGIT = """Your OTP is {code}. Do not share it with anyone. {bank}
{code} is your verification code. It expires in {n} minutes
{bank}: {money} debited from your account. Available balance {money}
{bank}: {money} credited to your account on {day}
Your card ending {code} was used for {money} at a grocery store
{bank} will never ask for your PIN or password. Stay alert
Your parcel has shipped and will arrive on {day}
Your order is out for delivery. The rider will call you
Your electricity bill of {money} is due on {day}
Reminder: your appointment with the dentist is on {day} at {n} pm
Hey, are we still meeting on {day}?
Can you send me the notes from class today
I will be home late, please start dinner without me
Happy birthday! Hope you have a wonderful year
Mum, I reached the hostel safely
I paid the rent, {money}. Please check when you can
You won the match yesterday, congratulations to the whole team
Your library book is due on {day}
The exam has been moved to {day}. Check the portal
Please call me when you are free, it is about the project
Your mobile package expires on {day}. Recharge to continue
Thanks for your payment of {money}. Your receipt number is {code}
Can you lend me {money} until {day}? I will return it
Lunch at {n}? I am near the office"""
SLOTS = {"bank":["HBL","Chase","City Bank","Barclays"],"url":["secure-verify.xyz","bit.ly/a8k2","www.acc-update.top"],
 "money":["Rs 5,000","$250","Rs 50,000"],"phone":["03001234567","+44 7700 900123"],"code":["4821","773902","1590"],
 "n":["3","6"],"day":["Monday","Friday","12 May"]}

def rows():
    import random
    r = random.Random(42)
    for label, block in ((1, FRAUD), (0, LEGIT)):
        for i, tpl in enumerate(block.split("\n")):
            for _ in range(6):
                yield tpl.format(**{k: r.choice(v) for k, v in SLOTS.items()}), label, f"seed-{label}-{i}"
