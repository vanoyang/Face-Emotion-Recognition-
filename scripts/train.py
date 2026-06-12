best_val = 0.0

# ==========================================================
# TRAIN FUNCTION
# ==========================================================

def train_one_epoch():
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    loop = tqdm(train_loader, desc="Training", leave=False)

    for images, labels in loop:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        loop.set_postfix(loss=loss.item())
        del images, labels, outputs

    return total_loss / len(train_loader), 100 * correct / total
    
    
# ==========================================================
# VALIDATION FUNCTION
# ==========================================================

def validate():
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    loop = tqdm(val_loader, desc="Validation", leave=False)

    with torch.no_grad():
        for images, labels in loop:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            loop.set_postfix(loss=loss.item())
            del images, labels, outputs

    return total_loss / len(val_loader), 100 * correct / total



# ==========================================================
# TRAIN LOOP
# ==========================================================

for epoch in range(EPOCHS):

    print(f"\nEpoch [{epoch+1}/{EPOCHS}]")

    train_loss, train_acc = train_one_epoch()
    val_loss, val_acc = validate()

    if val_acc > best_val:
        best_val = val_acc
        torch.save(model.state_dict(), "best.pth")
    
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}%")
    print("-" * 50)
# ==========================================================
# SAVE MODEL
# ==========================================================
torch.save(model.state_dict(), "emotion_model.pth")

print("Training Finished. Model Saved.")
